from __future__ import annotations

from datetime import datetime
from pathlib import Path
from time import perf_counter
import json
import sys

import cv2
import numpy as np
from PyQt6.QtCore import QSettings, Qt, QTimer
from PyQt6.QtGui import QAction, QColor, QImage, QKeySequence, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDockWidget,
    QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGraphicsPixmapItem,
    QGraphicsScene, QGraphicsView, QGroupBox, QHBoxLayout, QInputDialog, QLabel,
    QLineEdit, QListWidget, QMainWindow, QMessageBox, QPushButton, QSpinBox,
    QSplitter, QStatusBar, QTabWidget, QTableWidget, QTableWidgetItem, QTextEdit,
    QToolBar, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from .cameras import CameraRegistry, SimulationCamera
from .communications import CommunicationHub
from .models import InspectionJob, JobStore, Region, ToolConfig
from .regions import pixel_points
from .tools import InspectionEngine, ToolResult, annotate


def pixmap(image: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w, c = rgb.shape
    return QPixmap.fromImage(QImage(rgb.data, w, h, c*w, QImage.Format.Format_RGB888).copy())


class ImageView(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.item = QGraphicsPixmapItem()
        self.scene.addItem(self.item)
        self.setBackgroundBrush(QColor("#111827"))
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setRenderHints(self.renderHints())

    def set_image(self, image: np.ndarray | None):
        if image is None:
            self.item.setPixmap(QPixmap())
            return
        self.item.setPixmap(pixmap(image))
        self.scene.setSceneRect(self.item.boundingRect())
        self.fitInView(self.item, Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self.item.pixmap().isNull():
            self.fitInView(self.item, Qt.AspectRatioMode.KeepAspectRatio)


class CalibrationDialog(QDialog):
    def __init__(self, job: InspectionJob, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Calibration")
        form = QFormLayout(self)
        self.x = QDoubleSpinBox(); self.x.setRange(.000001,10000); self.x.setDecimals(6); self.x.setValue(job.calibration.mm_per_pixel_x)
        self.y = QDoubleSpinBox(); self.y.setRange(.000001,10000); self.y.setDecimals(6); self.y.setValue(job.calibration.mm_per_pixel_y)
        self.ox = QDoubleSpinBox(); self.ox.setRange(-1e6,1e6); self.ox.setValue(job.calibration.origin_x)
        self.oy = QDoubleSpinBox(); self.oy.setRange(-1e6,1e6); self.oy.setValue(job.calibration.origin_y)
        self.rotation = QDoubleSpinBox(); self.rotation.setRange(-360,360); self.rotation.setValue(job.calibration.rotation_deg)
        form.addRow("X scale (mm/pixel)",self.x); form.addRow("Y scale (mm/pixel)",self.y)
        form.addRow("World origin X",self.ox); form.addRow("World origin Y",self.oy); form.addRow("Rotation (degrees)",self.rotation)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject); form.addRow(buttons)


class MainWindow(QMainWindow):
    TOOL_TYPES = ["pattern","edge","blob","measurement","ocr_ocv","barcode_qr","color","presence","defect","classification"]
    REGION_TYPES = ["rectangle","rotated_rectangle","circle","polygon","line","freeform"]

    def __init__(self):
        super().__init__()
        self.job = InspectionJob(name="PatternLens Industrial Demo")
        self.job_path: Path | None = None
        self.registry = CameraRegistry()
        self.camera = self.registry.driver("simulation")
        self.engine = InspectionEngine()
        self.communication = CommunicationHub()
        self.current_image: np.ndarray | None = None
        self.last_results: list[ToolResult] = []
        self.running = False
        self.cycle = 0
        self.timer = QTimer(self); self.timer.timeout.connect(self.acquire_and_run)
        self.setWindowTitle("PatternLens Industrial Vision Suite 2")
        self.resize(1540, 940)
        self._build_ui(); self._build_actions(); self.refresh_tree(); self.update_status()
        self._restore_layout()
        self.log("SYSTEM", "Version 2 workstation ready in simulation mode")

    def _build_ui(self):
        self.view = ImageView()
        central = QFrame(); center_layout = QVBoxLayout(central); center_layout.setContentsMargins(4,4,4,4)
        runbar = QHBoxLayout()
        self.run_btn = QPushButton("▶ RUN"); self.run_btn.setObjectName("runButton"); self.run_btn.clicked.connect(self.start_run)
        self.stop_btn = QPushButton("■ STOP"); self.stop_btn.setObjectName("stopButton"); self.stop_btn.clicked.connect(self.stop_run)
        trigger = QPushButton("⚡ TRIGGER"); trigger.setObjectName("triggerButton"); trigger.clicked.connect(self.acquire_and_run)
        self.job_badge = QLabel("JOB: New inspection"); self.camera_badge = QLabel("● OFFLINE"); self.cycle_badge = QLabel("Cycle —")
        for widget in (self.run_btn,self.stop_btn,trigger,self.job_badge,self.camera_badge,self.cycle_badge): runbar.addWidget(widget)
        runbar.addStretch(); center_layout.addLayout(runbar); center_layout.addWidget(self.view,1); self.setCentralWidget(central)

        self.tree = QTreeWidget(); self.tree.setHeaderLabels(["Project / Camera / Tools","Status"]); self.tree.itemSelectionChanged.connect(self.selection_changed)
        left = QDockWidget("Inspection Explorer",self); left.setWidget(self.tree); left.setObjectName("explorer"); self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea,left)

        settings = QWidget(); form = QFormLayout(settings)
        self.sel_name = QLineEdit(); self.sel_name.editingFinished.connect(self.apply_settings)
        self.sel_enabled = QCheckBox(); self.sel_enabled.stateChanged.connect(self.apply_settings)
        self.sel_min = QDoubleSpinBox(); self.sel_min.setRange(-1e9,1e9); self.sel_min.setSpecialValueText("None"); self.sel_min.valueChanged.connect(self.apply_settings)
        self.sel_max = QDoubleSpinBox(); self.sel_max.setRange(-1e9,1e9); self.sel_max.setSpecialValueText("None"); self.sel_max.valueChanged.connect(self.apply_settings)
        self.sel_region = QComboBox(); self.sel_region.currentIndexChanged.connect(self.apply_settings)
        self.sel_params = QTextEdit(); self.sel_params.setMaximumHeight(180)
        apply_params = QPushButton("Apply JSON parameters"); apply_params.clicked.connect(self.apply_settings)
        form.addRow("Name",self.sel_name); form.addRow("Enabled",self.sel_enabled); form.addRow("Minimum",self.sel_min); form.addRow("Maximum",self.sel_max)
        form.addRow("Region",self.sel_region); form.addRow("Parameters",self.sel_params); form.addRow(apply_params)
        self.help_label = QLabel("Select a tool or region to configure it."); self.help_label.setWordWrap(True); form.addRow(self.help_label)
        right = QDockWidget("Properties",self); right.setWidget(settings); right.setObjectName("properties"); self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea,right)

        tabs = QTabWidget()
        self.results_table = QTableWidget(0,8); self.results_table.setHorizontalHeaderLabels(["Tool","Type","Value","Unit","Min","Max","Status","Time ms"])
        self.log_view = QTableWidget(0,3); self.log_view.setHorizontalHeaderLabels(["Time","Source","Message"])
        self.comm_view = QListWidget(); self.history_view = QListWidget()
        tabs.addTab(self.results_table,"Results"); tabs.addTab(self.log_view,"Logs"); tabs.addTab(self.comm_view,"Communications"); tabs.addTab(self.history_view,"Job History")
        bottom = QDockWidget("Results & Diagnostics",self); bottom.setWidget(tabs); bottom.setObjectName("diagnostics"); self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea,bottom)
        self.setStatusBar(QStatusBar())
        self.setStyleSheet("""
          QMainWindow,QWidget{background:#0b1220;color:#dbeafe;font:13px 'Segoe UI'}
          QDockWidget::title{background:#172033;padding:7px;font-weight:600} QTreeWidget,QTableWidget,QListWidget,QTextEdit,QLineEdit,QComboBox,QDoubleSpinBox{background:#101827;border:1px solid #334155;border-radius:3px}
          QPushButton{background:#1e293b;border:1px solid #475569;border-radius:5px;padding:8px;font-weight:600} QPushButton:hover{border-color:#38bdf8}
          #runButton{background:#166534;color:white;font-size:15px} #stopButton{background:#991b1b;color:white;font-size:15px} #triggerButton{background:#0369a1;color:white;font-size:15px}
          QHeaderView::section{background:#172033;color:#bae6fd;padding:5px;border:0} QTabBar::tab{background:#172033;padding:7px 16px} QTabBar::tab:selected{background:#075985}
        """)

    def _build_actions(self):
        menu = self.menuBar(); file = menu.addMenu("&File"); camera = menu.addMenu("&Camera"); tools = menu.addMenu("&Tools"); regions = menu.addMenu("&Regions"); setup = menu.addMenu("&Setup")
        actions = [(file,"New Job",self.new_job,"Ctrl+N"),(file,"Open Job",self.open_job,"Ctrl+O"),(file,"Save Job",self.save_job,"Ctrl+S"),(file,"Save Job As",self.save_job_as,"Ctrl+Shift+S"),(file,"Duplicate Job",self.duplicate_job,None),(file,"Import Job",self.open_job,None),(file,"Export Job",self.save_job_as,None)]
        for parent,text,callback,key in actions:
            action=QAction(text,self); action.triggered.connect(callback)
            if key: action.setShortcut(QKeySequence(key))
            parent.addAction(action)
        for text,callback in (("Discover",self.discover_cameras),("Connect",self.connect_camera),("Disconnect",self.disconnect_camera),("Select Simulation Source",self.select_source),("Single Acquisition",self.acquire_only)):
            action=QAction(text,self); action.triggered.connect(callback); camera.addAction(action)
        for tool_type in self.TOOL_TYPES:
            action=QAction(tool_type.replace("_"," ").title(),self); action.triggered.connect(lambda checked=False,t=tool_type:self.add_tool(t)); tools.addAction(action)
        for shape in self.REGION_TYPES:
            action=QAction(shape.replace("_"," ").title(),self); action.triggered.connect(lambda checked=False,s=shape:self.add_region(s)); regions.addAction(action)
        calibration=QAction("Calibration",self); calibration.triggered.connect(self.edit_calibration); setup.addAction(calibration)
        comm=QAction("Communication Status",self); comm.triggered.connect(self.show_communication_status); setup.addAction(comm)
        toolbar=QToolBar("Main",self); toolbar.setObjectName("mainToolbar"); self.addToolBar(toolbar)
        for text,callback in (("Open",self.open_job),("Save",self.save_job),("Source",self.select_source),("Acquire",self.acquire_only),("Add Tool",lambda:self.add_tool("presence")),("Add ROI",lambda:self.add_region("rectangle"))):
            action=QAction(text,self); action.triggered.connect(callback); toolbar.addAction(action)

    def refresh_tree(self):
        self.tree.clear()
        job_item=QTreeWidgetItem([self.job.name,f"r{self.job.revision}"]); job_item.setData(0,Qt.ItemDataRole.UserRole,("job",None)); self.tree.addTopLevelItem(job_item)
        camera=QTreeWidgetItem(["Camera",self.job.camera.driver]); camera.setData(0,Qt.ItemDataRole.UserRole,("camera",None)); job_item.addChild(camera)
        region_root=QTreeWidgetItem(["Regions",str(len(self.job.regions))]); job_item.addChild(region_root)
        for region in self.job.regions:
            child=QTreeWidgetItem([region.name,region.shape]); child.setData(0,Qt.ItemDataRole.UserRole,("region",region.id)); region_root.addChild(child)
        tool_root=QTreeWidgetItem(["Tools",str(len(self.job.tools))]); job_item.addChild(tool_root)
        for tool in self.job.tools:
            child=QTreeWidgetItem([tool.name,tool.type]); child.setData(0,Qt.ItemDataRole.UserRole,("tool",tool.id)); tool_root.addChild(child)
        job_item.setExpanded(True); region_root.setExpanded(True); tool_root.setExpanded(True)
        self.job_badge.setText(f"JOB: {self.job.name} · r{self.job.revision}")

    def selected_object(self):
        items=self.tree.selectedItems()
        if not items: return None,None
        kind,identity=items[0].data(0,Qt.ItemDataRole.UserRole) or (None,None)
        collection=self.job.tools if kind=="tool" else self.job.regions if kind=="region" else []
        return kind,next((x for x in collection if x.id==identity),None)

    def selection_changed(self):
        kind,obj=self.selected_object()
        for widget in (self.sel_name,self.sel_enabled,self.sel_min,self.sel_max,self.sel_region,self.sel_params): widget.blockSignals(True)
        if kind=="tool" and obj:
            self.sel_name.setText(obj.name); self.sel_enabled.setChecked(obj.enabled); self.sel_min.setValue(obj.min_value if obj.min_value is not None else self.sel_min.minimum()); self.sel_max.setValue(obj.max_value if obj.max_value is not None else self.sel_max.minimum())
            self.sel_region.clear(); self.sel_region.addItem("Full image",None)
            for region in self.job.regions:self.sel_region.addItem(region.name,region.id)
            self.sel_region.setCurrentIndex(max(0,self.sel_region.findData(obj.region_id))); self.sel_params.setPlainText(json.dumps(obj.parameters,indent=2)); self.help_label.setText(f"{obj.type}: configure limits, region, and JSON parameters.")
        elif kind=="region" and obj:
            self.sel_name.setText(obj.name); self.sel_enabled.setChecked(obj.include); self.sel_params.setPlainText(json.dumps({"shape":obj.shape,"points":obj.points,"rotation":obj.rotation,"locked":obj.locked},indent=2)); self.help_label.setText("Region coordinates are normalized 0–1. Use JSON for precise geometry.")
        for widget in (self.sel_name,self.sel_enabled,self.sel_min,self.sel_max,self.sel_region,self.sel_params): widget.blockSignals(False)

    def apply_settings(self):
        kind,obj=self.selected_object()
        if obj is None:return
        obj.name=self.sel_name.text().strip() or obj.name
        try:data=json.loads(self.sel_params.toPlainText() or "{}")
        except json.JSONDecodeError as exc:self.statusBar().showMessage(f"Invalid JSON: {exc}");return
        if kind=="tool":
            obj.enabled=self.sel_enabled.isChecked(); obj.min_value=None if self.sel_min.value()==self.sel_min.minimum() else self.sel_min.value(); obj.max_value=None if self.sel_max.value()==self.sel_max.minimum() else self.sel_max.value(); obj.region_id=self.sel_region.currentData(); obj.parameters=data
        else:
            obj.include=self.sel_enabled.isChecked(); obj.shape=data.get("shape",obj.shape); obj.points=data.get("points",obj.points); obj.rotation=float(data.get("rotation",obj.rotation)); obj.locked=bool(data.get("locked",obj.locked))
        self.refresh_tree()

    def add_tool(self,tool_type):
        defaults={"presence":{"threshold":100},"blob":{"threshold":128,"min_area":100},"edge":{"low":50,"high":150},"measurement":{"metric":"distance"},"color":{"target_bgr":[128,128,128]},"pattern":{"template_path":""}}
        tool=ToolConfig(name=f"{tool_type.replace('_',' ').title()} {len(self.job.tools)+1}",type=tool_type,parameters=defaults.get(tool_type,{}))
        self.job.tools.append(tool);self.refresh_tree();self.log("JOB",f"Added {tool.type} tool")

    def add_region(self,shape):
        points=[[.2,.2],[.8,.8]] if shape in {"rectangle","line"} else [[.5,.5],[.75,.5]] if shape=="circle" else [[.2,.2],[.8,.2],[.8,.8],[.2,.8]]
        region=Region(name=f"{shape.replace('_',' ').title()} {len(self.job.regions)+1}",shape=shape,points=points);self.job.regions.append(region);self.refresh_tree();self.log("JOB",f"Added {shape} region")

    def select_source(self):
        folder=QFileDialog.getExistingDirectory(self,"Simulation image folder")
        if folder:
            self.job.image_source=folder
            if isinstance(self.camera,SimulationCamera):self.camera.set_source(folder)
            self.log("CAMERA",f"Simulation source: {folder}")

    def discover_cameras(self):
        found=[]
        for name,driver in self.registry.drivers.items():
            try:found.extend(driver.discover())
            except Exception as exc:self.log("CAMERA",f"{name} discovery error: {exc}")
        text="\n".join(f"{c.driver}: {c.model} · {c.address} · {c.serial}" for c in found) or "No hardware cameras found. Simulation remains available."
        QMessageBox.information(self,"Camera Discovery",text)

    def connect_camera(self):
        try:
            if isinstance(self.camera,SimulationCamera) and self.job.image_source:self.camera.set_source(self.job.image_source)
            info=self.camera.connect(self.job.camera.address);self.camera.configure(self.job.camera);self.log("CAMERA",f"Connected {info.model} ({info.serial})");self.update_status()
        except Exception as exc:self.log("ERROR",str(exc));QMessageBox.critical(self,"Camera connection",str(exc))

    def disconnect_camera(self):self.stop_run();self.camera.disconnect();self.update_status();self.log("CAMERA","Disconnected")
    def start_run(self):
        if not self.camera.health().online:self.connect_camera()
        if self.camera.health().online:self.running=True;self.timer.start(250);self.update_status();self.log("RUN","Continuous inspection started")
    def stop_run(self):self.running=False;self.timer.stop();self.update_status();self.log("RUN","Inspection stopped")
    def acquire_only(self):
        try:
            if not self.camera.health().online:self.connect_camera()
            self.current_image=self.camera.acquire();self.view.set_image(self.current_image);self.update_status()
        except Exception as exc:self.log("ERROR",f"Acquisition: {exc}")

    def acquire_and_run(self):
        started=perf_counter()
        try:
            if not self.camera.health().online:self.connect_camera()
            image=self.camera.acquire();results=self.engine.run(image,self.job.tools,self.job.regions,self.job.calibration);self.last_results=results
            passed=all(r.passed for r in results) if results else False;display=annotate(image,results);self.current_image=image;self.view.set_image(display);self.populate_results(results)
            cycle_ms=(perf_counter()-started)*1000;self.cycle+=1;self.cycle_badge.setText(f"Cycle {self.cycle} · {cycle_ms:.1f} ms · {'PASS' if passed else 'FAIL'}");self.cycle_badge.setStyleSheet(f"font-weight:700;color:{'#4ade80' if passed else '#f87171'}")
            payload=self.job.communication.output_format.format(job=self.job.name,status="PASS" if passed else "FAIL",cycle_ms=cycle_ms)
            for response in self.communication.send(payload,self.job.communication):self.comm_view.addItem(f"{datetime.now():%H:%M:%S} {response.protocol} {'OK' if response.success else 'ERROR'} — {response.message}")
        except Exception as exc:
            self.log("ERROR",f"Inspection cycle: {exc}")
            if self.job.camera.auto_reconnect:self.camera.disconnect()

    def populate_results(self,results):
        self.results_table.setRowCount(len(results))
        for row,result in enumerate(results):
            values=[result.name,result.tool_type,str(result.value),result.unit,"" if result.minimum is None else str(result.minimum),"" if result.maximum is None else str(result.maximum),"PASS" if result.passed else "FAIL",f"{result.elapsed_ms:.2f}"]
            for col,value in enumerate(values):
                item=QTableWidgetItem(value)
                if col==6:item.setForeground(QColor("#4ade80" if result.passed else "#f87171"))
                self.results_table.setItem(row,col,item)

    def log(self,source,message):
        row=self.log_view.rowCount();self.log_view.insertRow(row)
        for col,value in enumerate((datetime.now().strftime("%H:%M:%S.%f")[:-3],source,message)):self.log_view.setItem(row,col,QTableWidgetItem(value))
        self.log_view.scrollToBottom()

    def update_status(self):
        health=self.camera.health();self.camera_badge.setText(f"● {'ONLINE' if health.online else 'OFFLINE'} · {health.message}");self.camera_badge.setStyleSheet(f"font-weight:700;color:{'#4ade80' if health.online else '#f87171'}")
        self.stop_btn.setEnabled(self.running);self.run_btn.setEnabled(not self.running)

    def new_job(self):self.stop_run();self.job=InspectionJob();self.job_path=None;self.refresh_tree();self.log("JOB","New job created")
    def open_job(self):
        path,_=QFileDialog.getOpenFileName(self,"Open inspection job","","Inspection Jobs (*.ivjob *.json)")
        if path:
            try:self.job=JobStore.load(path);self.job_path=Path(path);self.refresh_tree();self.refresh_history();self.log("JOB",f"Opened {path}")
            except Exception as exc:QMessageBox.critical(self,"Open job",str(exc))
    def save_job(self):
        if self.job_path is None:return self.save_job_as()
        try:JobStore.save(self.job,self.job_path);self.refresh_tree();self.refresh_history();self.log("JOB",f"Saved {self.job_path}")
        except Exception as exc:QMessageBox.critical(self,"Save job",str(exc))
    def save_job_as(self):
        path,_=QFileDialog.getSaveFileName(self,"Save inspection job",f"{self.job.name.replace(' ','_')}.ivjob","Inspection Jobs (*.ivjob)")
        if path:self.job_path=Path(path);self.save_job()
    def duplicate_job(self):
        self.job.id=InspectionJob().id;self.job.name+= " Copy";self.job.revision=1;self.job_path=None;self.save_job_as()
    def refresh_history(self):
        self.history_view.clear()
        if not self.job_path:return
        folder=self.job_path.parent/".history"/self.job_path.stem
        for path in sorted(folder.glob("*.ivjob"),reverse=True):self.history_view.addItem(path.name)

    def edit_calibration(self):
        dialog=CalibrationDialog(self.job,self)
        if dialog.exec():
            self.job.calibration.mm_per_pixel_x=dialog.x.value();self.job.calibration.mm_per_pixel_y=dialog.y.value();self.job.calibration.origin_x=dialog.ox.value();self.job.calibration.origin_y=dialog.oy.value();self.job.calibration.rotation_deg=dialog.rotation.value();self.log("CALIBRATION","Calibration updated")
    def show_communication_status(self):QMessageBox.information(self,"Factory Integration","\n".join(f"{k}: {v}" for k,v in self.communication.architecture_status().items()))

    def _restore_layout(self):
        settings=QSettings("PatternLens","IndustrialVision2");geometry=settings.value("geometry");state=settings.value("state")
        if geometry:self.restoreGeometry(geometry)
        if state:self.restoreState(state)
    def closeEvent(self,event):
        self.stop_run();settings=QSettings("PatternLens","IndustrialVision2");settings.setValue("geometry",self.saveGeometry());settings.setValue("state",self.saveState());super().closeEvent(event)


def main() -> int:
    app=QApplication(sys.argv);app.setOrganizationName("PatternLens");app.setApplicationName("Industrial Vision Suite 2");window=MainWindow();window.show();return app.exec()
