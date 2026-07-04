from __future__ import annotations

import cv2
import numpy as np
from PyQt6.QtCore import QPoint, QRect, Qt, pyqtSignal
from PyQt6.QtGui import QImage, QMouseEvent, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QLabel, QSizePolicy


def ndarray_to_pixmap(image: np.ndarray) -> QPixmap:
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w, channels = rgb.shape
    qimage = QImage(rgb.data, w, h, channels * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimage)


class ImageCanvas(QLabel):
    selectionChanged = pyqtSignal(bool)

    def __init__(self, selectable: bool = False):
        super().__init__("Drop or open an image")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(520, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background:#111827; color:#94a3b8; border:1px solid #334155; border-radius:8px;")
        self.selectable = selectable
        self.image: np.ndarray | None = None
        self._pixmap = QPixmap()
        self._display_rect = QRect()
        self._start: QPoint | None = None
        self._end: QPoint | None = None

    def set_image(self, image: np.ndarray | None) -> None:
        self.image = None if image is None else image.copy()
        self._pixmap = QPixmap() if image is None else ndarray_to_pixmap(image)
        self._start = self._end = None
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.update()

    def paintEvent(self, event) -> None:
        if self._pixmap.isNull():
            super().paintEvent(event)
            return
        painter = QPainter(self)
        scaled = self._pixmap.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        x, y = (self.width() - scaled.width()) // 2, (self.height() - scaled.height()) // 2
        self._display_rect = QRect(x, y, scaled.width(), scaled.height())
        painter.drawPixmap(x, y, scaled)
        if self._start and self._end:
            painter.setPen(QPen(Qt.GlobalColor.cyan, 2, Qt.PenStyle.DashLine))
            painter.fillRect(QRect(self._start, self._end).normalized(), Qt.GlobalColor.transparent)
            painter.drawRect(QRect(self._start, self._end).normalized())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.selectable and event.button() == Qt.MouseButton.LeftButton and self._display_rect.contains(event.position().toPoint()):
            self._start = self._end = event.position().toPoint()
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._start is not None:
            point = event.position().toPoint()
            point.setX(max(self._display_rect.left(), min(point.x(), self._display_rect.right())))
            point.setY(max(self._display_rect.top(), min(point.y(), self._display_rect.bottom())))
            self._end = point
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._start is not None:
            self._end = event.position().toPoint()
            self.selectionChanged.emit(self.selection_rect().width() >= 12 and self.selection_rect().height() >= 12)
            self.update()

    def selection_rect(self) -> QRect:
        return QRect(self._start, self._end).normalized() if self._start and self._end else QRect()

    def selected_image(self) -> np.ndarray | None:
        if self.image is None or self._display_rect.isEmpty():
            return None
        rect = self.selection_rect().intersected(self._display_rect)
        if rect.width() < 12 or rect.height() < 12:
            return self.image.copy()
        sx = self.image.shape[1] / self._display_rect.width()
        sy = self.image.shape[0] / self._display_rect.height()
        x1 = int((rect.left() - self._display_rect.left()) * sx)
        y1 = int((rect.top() - self._display_rect.top()) * sy)
        x2 = int((rect.right() - self._display_rect.left()) * sx)
        y2 = int((rect.bottom() - self._display_rect.top()) * sy)
        return self.image[y1:y2, x1:x2].copy()
