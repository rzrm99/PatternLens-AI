from __future__ import annotations

import csv
from pathlib import Path
import sys

import cv2
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QIcon
from PyQt6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QListWidget,
    QMainWindow, QMessageBox, QPushButton, QSlider, QSplitter, QStatusBar,
    QToolBar, QVBoxLayout, QWidget,
)

from .model import PatternModel
from .widgets import ImageCanvas


IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model = PatternModel("My pattern")
        self.current_source: Path | None = None
        self.current_image = None
        self.current_result = None
        self.batch_results: list[tuple[str, int, float]] = []
        self.setWindowTitle("PatternLens AI — Teach. Detect. Discover.")
        self.resize(1280, 780)
        self.setAcceptDrops(True)
        self._build_ui()
        self._build_menu()
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Start by opening a training image")

    def _build_ui(self):
        root = QWidget()
        layout = QHBoxLayout(root)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        sidebar = QWidget()
        side = QVBoxLayout(sidebar)
        title = QLabel("PATTERNLENS AI")
        title.setStyleSheet("font-size:20px;font-weight:700;color:#22d3ee;padding:8px 0;")
        side.addWidget(title)
        side.addWidget(QLabel("1 · Teach the pattern"))
        self.open_training_btn = QPushButton("Open training image")
        self.open_training_btn.clicked.connect(self.open_training_image)
        side.addWidget(self.open_training_btn)
        self.add_example_btn = QPushButton("Add selected pattern")
        self.add_example_btn.setEnabled(False)
        self.add_example_btn.clicked.connect(self.add_example)
        side.addWidget(self.add_example_btn)
        self.examples = QListWidget()
        self.examples.setMinimumWidth(260)
        side.addWidget(self.examples, 1)
        remove = QPushButton("Remove selected example")
        remove.clicked.connect(self.remove_example)
        side.addWidget(remove)
        side.addSpacing(14)
        side.addWidget(QLabel("2 · Find it elsewhere"))
        test = QPushButton("Open target image")
        test.clicked.connect(self.open_target_image)
        side.addWidget(test)
        batch = QPushButton("Scan image folder")
        batch.clicked.connect(self.scan_folder)
        side.addWidget(batch)
        side.addWidget(QLabel("Match strictness"))
        self.threshold = QSlider(Qt.Orientation.Horizontal)
        self.threshold.setRange(20, 80)
        self.threshold.setValue(35)
        self.threshold.setToolTip("Higher values reject uncertain detections")
        side.addWidget(self.threshold)
        self.detect_btn = QPushButton("Detect pattern")
        self.detect_btn.setStyleSheet("font-weight:700;background:#0891b2;padding:10px;border-radius:6px;")
        self.detect_btn.clicked.connect(self.detect_current)
        side.addWidget(self.detect_btn)
        export = QPushButton("Export annotated image")
        export.clicked.connect(self.export_result)
        side.addWidget(export)

        self.canvas = ImageCanvas(selectable=True)
        self.canvas.selectionChanged.connect(self.add_example_btn.setEnabled)
        instructions = QLabel("Training: drag a box around the pattern, then add it. Target: click Detect pattern.")
        instructions.setAlignment(Qt.AlignmentFlag.AlignCenter)
        instructions.setStyleSheet("color:#94a3b8;padding:6px;")
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.addWidget(instructions)
        center_layout.addWidget(self.canvas, 1)

        splitter.addWidget(sidebar)
        splitter.addWidget(center)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter)
        self.setCentralWidget(root)
        self.setStyleSheet("""
            QMainWindow,QWidget{background:#0f172a;color:#e2e8f0;font-size:13px}
            QPushButton{background:#1e293b;border:1px solid #475569;padding:7px;border-radius:5px}
            QPushButton:hover{border-color:#22d3ee} QPushButton:disabled{color:#64748b}
            QListWidget{background:#111827;border:1px solid #334155;border-radius:5px}
            QMenuBar,QMenu,QToolBar{background:#111827;color:#e2e8f0}
        """)

    def _build_menu(self):
        toolbar = QToolBar("Project")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        for text, callback in (("New", self.new_project), ("Open project", self.open_project), ("Save project", self.save_project)):
            action = QAction(text, self)
            action.triggered.connect(callback)
            toolbar.addAction(action)

    def _read_image(self, path: str):
        image = cv2.imread(path)
        if image is None:
            QMessageBox.warning(self, "Image error", f"Could not open:\n{path}")
        return image

    def open_training_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open training image", "", IMAGE_FILTER)
        if path:
            image = self._read_image(path)
            if image is not None:
                self.current_source, self.current_image = Path(path), image
                self.canvas.selectable = True
                self.canvas.set_image(image)
                self.statusBar().showMessage("Drag a box around the pattern. Use the full image if no box is drawn.")

    def add_example(self):
        crop = self.canvas.selected_image()
        if crop is None:
            return
        default = self.current_source.stem if self.current_source else f"Example {len(self.model.examples)+1}"
        name, ok = QInputDialog.getText(self, "Name example", "Example name:", text=default)
        if not ok:
            return
        try:
            self.model.add_example(crop, name or default)
            self.examples.addItem(f"✓ {name or default}  ({crop.shape[1]}×{crop.shape[0]})")
            self.add_example_btn.setEnabled(False)
            self.statusBar().showMessage(f"Learned example {len(self.model.examples)}")
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot learn this crop", str(exc))

    def remove_example(self):
        row = self.examples.currentRow()
        if row >= 0:
            self.model.remove_example(row)
            self.examples.takeItem(row)

    def open_target_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open target image", "", IMAGE_FILTER)
        if path:
            image = self._read_image(path)
            if image is not None:
                self.current_source, self.current_image = Path(path), image
                self.current_result = None
                self.canvas.selectable = False
                self.canvas.set_image(image)
                self.statusBar().showMessage("Target loaded — click Detect pattern")

    def detect_current(self):
        if self.current_image is None:
            QMessageBox.information(self, "No target", "Open a target image first.")
            return
        try:
            detections = self.model.detect(self.current_image, confidence_threshold=self.threshold.value()/100)
        except ValueError as exc:
            QMessageBox.information(self, "Teach a pattern", str(exc))
            return
        self.current_result = self.model.annotate(self.current_image, detections)
        self.canvas.set_image(self.current_result)
        if detections:
            best = max(d.confidence for d in detections)
            self.statusBar().showMessage(f"Found {len(detections)} match(es) · best confidence {best:.0%}")
        else:
            self.statusBar().showMessage("No confident match found — try another example or lower strictness")

    def scan_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose folder of target images")
        if not folder or not self.model.trained:
            if folder:
                QMessageBox.information(self, "Teach a pattern", "Add at least one training example first.")
            return
        output = Path(folder) / "patternlens_results"
        output.mkdir(exist_ok=True)
        self.batch_results.clear()
        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
        files = [p for p in Path(folder).iterdir() if p.suffix.lower() in extensions]
        for index, path in enumerate(files, 1):
            QApplication.processEvents()
            image = cv2.imread(str(path))
            if image is None:
                continue
            detections = self.model.detect(image, confidence_threshold=self.threshold.value()/100)
            best = max((d.confidence for d in detections), default=0.0)
            self.batch_results.append((path.name, len(detections), best))
            if detections:
                cv2.imwrite(str(output / path.name), self.model.annotate(image, detections))
            self.statusBar().showMessage(f"Scanning {index}/{len(files)}: {path.name}")
        with (output / "results.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["file", "detections", "best_confidence"])
            writer.writerows((name, count, f"{score:.4f}") for name, count, score in self.batch_results)
        QMessageBox.information(self, "Folder scan complete", f"Scanned {len(files)} image(s).\nResults: {output}")

    def export_result(self):
        if self.current_result is None:
            QMessageBox.information(self, "Nothing to export", "Run detection first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export result", "patternlens_result.png", IMAGE_FILTER)
        if path:
            cv2.imwrite(path, self.current_result)

    def new_project(self):
        self.model = PatternModel("My pattern")
        self.examples.clear()
        self.canvas.set_image(None)
        self.current_image = self.current_result = None
        self.statusBar().showMessage("New project — open a training image")

    def save_project(self):
        if not self.model.trained:
            QMessageBox.information(self, "Empty project", "Add a pattern example before saving.")
            return
        name, ok = QInputDialog.getText(self, "Pattern name", "Pattern name:", text=self.model.name)
        if not ok:
            return
        folder = QFileDialog.getExistingDirectory(self, "Choose where to save the project")
        if folder:
            self.model.name = name or self.model.name
            destination = Path(folder) / f"{self.model.name.replace(' ', '_')}.patternlens"
            self.model.save(destination)
            self.statusBar().showMessage(f"Project saved to {destination}")

    def open_project(self):
        folder = QFileDialog.getExistingDirectory(self, "Open a .patternlens project folder")
        if folder:
            try:
                self.model = PatternModel.load(folder)
                self.examples.clear()
                for example in self.model.examples:
                    h, w = example.image.shape[:2]
                    self.examples.addItem(f"✓ {example.name}  ({w}×{h})")
                self.statusBar().showMessage(f"Opened {self.model.name} with {len(self.model.examples)} example(s)")
            except Exception as exc:
                QMessageBox.critical(self, "Could not open project", str(exc))

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [u.toLocalFile() for u in event.mimeData().urls()]
        if paths:
            image = self._read_image(paths[0])
            if image is not None:
                self.current_source, self.current_image = Path(paths[0]), image
                self.canvas.set_image(image)


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("PatternLens AI")
    window = MainWindow()
    window.show()
    return app.exec()
