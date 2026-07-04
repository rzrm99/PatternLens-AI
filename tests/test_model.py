import cv2
import numpy as np

from patternlens.model import PatternModel


def patterned_image(size=220):
    image = np.full((size, size, 3), 245, np.uint8)
    cv2.rectangle(image, (25, 25), (195, 195), (30, 80, 220), 5)
    cv2.circle(image, (110, 110), 58, (20, 170, 70), 7)
    cv2.line(image, (45, 170), (175, 45), (200, 30, 120), 8)
    cv2.putText(image, "PL", (65, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (15, 15, 15), 4)
    return image


def test_detects_scaled_pattern():
    template = patterned_image()
    scene = np.full((500, 700, 3), 210, np.uint8)
    resized = cv2.resize(template, (300, 300))
    scene[100:400, 200:500] = resized
    model = PatternModel()
    model.add_example(template, "synthetic")
    detections = model.detect(scene, min_matches=8, confidence_threshold=0.25)
    assert detections
    assert detections[0].confidence >= 0.25


def test_save_and_load(tmp_path):
    model = PatternModel("Test")
    model.add_example(patterned_image(), "one")
    model.save(tmp_path)
    loaded = PatternModel.load(tmp_path)
    assert loaded.name == "Test"
    assert len(loaded.examples) == 1
