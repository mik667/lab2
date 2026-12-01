import os
import sys
import time

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPushButton, QRadioButton, QSizePolicy,
                               QVBoxLayout, QWidget)

KEYPOINTS_COLOR = (255, 0, 0)
MATCHING_LINES_COLOR = (193, 182, 255)
FOUND_IMAGE_COLOR = (0, 0, 255)

K_NEAREST = 2
UNIQUENESS_THRESHOLD = 0.8
SCALE_INCREMENT = 1.5
ROTATION_BINS = 20
RANSAC_REPROJ_THRESHOLD = 5.0
MIN_MATCHES = 4


def read_image(path):
    return cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_COLOR)


def vote_for_size_and_orientation(kp_obj, kp_scene, matches, scale_increment, rotation_bins):
    if len(matches) < MIN_MATCHES:
        return matches
    log_scales, rotations = [], []
    for m in matches:
        a, b = kp_obj[m.queryIdx], kp_scene[m.trainIdx]
        log_scales.append(np.log(b.size / a.size) / np.log(scale_increment))
        rotations.append((b.angle - a.angle) % 360.0)
    log_scales = np.array(log_scales)
    rotations = np.array(rotations)

    scale_bins = np.floor(log_scales - log_scales.min()).astype(int)
    rot_bins = (rotations / (360.0 / rotation_bins)).astype(int) % rotation_bins

    hist = np.zeros((scale_bins.max() + 1, rotation_bins), dtype=int)
    np.add.at(hist, (scale_bins, rot_bins), 1)
    threshold = max(1, int(hist.max() * 0.5))
    keep = hist[scale_bins, rot_bins] >= threshold
    return [m for m, k in zip(matches, keep) if k]


def is_good_quad(quad, scene_shape):
    pts = quad.reshape(-1, 2).astype(np.float32)
    if not cv.isContourConvex(pts):
        return False
    area = cv.contourArea(pts)
    h, w = scene_shape[:2]
    return 100 < area < 4 * w * h


class FeatureFinder:

    def __init__(self, nfeatures=0):
        self.sift = cv.SIFT_create(nfeatures=nfeatures)
        self.matcher = cv.BFMatcher(cv.NORM_L2)
        self.obj = None
        self.kp_obj = self.desc_obj = None

    def set_object(self, obj_bgr):
        self.obj = obj_bgr
        gray = cv.cvtColor(obj_bgr, cv.COLOR_BGR2GRAY)
        self.kp_obj, self.desc_obj = self.sift.detectAndCompute(gray, None)

    def process(self, scene_bgr, draw_keypoints, draw_lines):
        gray = cv.cvtColor(scene_bgr, cv.COLOR_BGR2GRAY)
        kp_scene, desc_scene = self.sift.detectAndCompute(gray, None)

        good = []
        homography = None
        if self.desc_obj is not None and desc_scene is not None and len(kp_scene) >= K_NEAREST:
            knn = self.matcher.knnMatch(self.desc_obj, desc_scene, k=K_NEAREST)
            good = [p[0] for p in knn if len(p) == 2 and p[0].distance < UNIQUENESS_THRESHOLD * p[1].distance]
            if len(good) >= MIN_MATCHES:
                good = vote_for_size_and_orientation(self.kp_obj, kp_scene, good, SCALE_INCREMENT, ROTATION_BINS)
            if len(good) >= MIN_MATCHES:
                src = np.float32([self.kp_obj[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                dst = np.float32([kp_scene[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                homography, mask = cv.findHomography(src, dst, cv.RANSAC, RANSAC_REPROJ_THRESHOLD)
                if homography is not None:
                    good = [m for m, ok in zip(good, mask.ravel()) if ok]

        obj_border = self.obj.copy()
        h_o, w_o = obj_border.shape[:2]
        cv.rectangle(obj_border, (1, 1), (w_o - 2, h_o - 2), FOUND_IMAGE_COLOR, 2)

        scene = scene_bgr.copy()
        found = False
        if homography is not None and len(good) >= MIN_MATCHES:
            corners = np.float32([[0, 0], [w_o, 0], [w_o, h_o], [0, h_o]]).reshape(-1, 1, 2)
            quad = cv.perspectiveTransform(corners, homography)
            if is_good_quad(quad, scene.shape):
                cv.polylines(scene, [np.int32(quad)], True, FOUND_IMAGE_COLOR, 3, cv.LINE_AA)
                found = True

        flags_kp = cv.DrawMatchesFlags_DEFAULT
        if draw_lines:
            matches_rev = [cv.DMatch(m.trainIdx, m.queryIdx, m.distance) for m in good]
            flags = flags_kp if draw_keypoints else cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
            result = cv.drawMatches(scene, kp_scene, obj_border, self.kp_obj, matches_rev, None,
                                    matchColor=MATCHING_LINES_COLOR, singlePointColor=KEYPOINTS_COLOR,
                                    flags=flags)
        else:
            if draw_keypoints:
                scene = cv.drawKeypoints(scene, kp_scene, None, KEYPOINTS_COLOR, flags_kp)
                obj_border = cv.drawKeypoints(obj_border, self.kp_obj, None, KEYPOINTS_COLOR, flags_kp)
            result = concat_horizontal(scene, obj_border)

        stats = {"kp_scene": len(kp_scene), "kp_obj": len(self.kp_obj), "matches": len(good), "found": found}
        return result, stats


def concat_horizontal(left, right):
    h = max(left.shape[0], right.shape[0])

    def pad(img):
        return cv.copyMakeBorder(img, 0, h - img.shape[0], 0, 0, cv.BORDER_CONSTANT, value=(0, 0, 0))

    return np.hstack([pad(left), pad(right)])


def save_image(path, image_bgr):
    ok, buf = cv.imencode(".png" if path.lower().endswith(".png") else ".jpg", image_bgr)
    if ok:
        buf.tofile(path)


IMAGE_FILTER = "Изображения (*.jpg *.jpeg *.png *.bmp *.tif *.tiff);;Все файлы (*)"


class ImageView(QLabel):

    def __init__(self, placeholder=""):
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(300, 200)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setStyleSheet("background:#ddd; color:#555; border:1px solid #aaa;")
        self._pixmap = None

    def set_image(self, image_bgr):
        rgb = cv.cvtColor(image_bgr, cv.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self._pixmap = QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())
        self._update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update()

    def _update(self):
        if self._pixmap is not None:
            self.setPixmap(self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class LWForm(QWidget):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Лабораторная работа 2 — SIFT")
        self.resize(1250, 650)

        self.finder = FeatureFinder()
        self.img_scene = None
        self._scene_path = self._obj_path = None
        self.capture = None
        self.result = None
        self.run_count = 0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.camera_tick)

        src = QGroupBox("Выберите источник изображения:")
        self.rdo_image_file = QRadioButton("Загрузить изображение")
        self.rdo_webcam = QRadioButton("Включить веб-камеру")
        self.rdo_image_file.setChecked(True)
        self.rdo_image_file.toggled.connect(self.on_source_change)
        self.index_of_camera = QLineEdit("0")
        self.index_of_camera.setFixedWidth(40)
        g = QGridLayout(src)
        g.addWidget(self.rdo_image_file, 0, 0, 1, 2)
        g.addWidget(self.rdo_webcam, 1, 0)
        g.addWidget(self.index_of_camera, 1, 1)

        self.txt_image_scene = QLineEdit()
        self.btn_image_scene = QPushButton("...")
        self.btn_image_scene.setFixedWidth(40)
        self.btn_image_scene.clicked.connect(self.choose_scene)
        self.txt_image_to_find = QLineEdit()
        btn_image_to_find = QPushButton("...")
        btn_image_to_find.setFixedWidth(40)
        btn_image_to_find.clicked.connect(self.choose_object)

        row_scene = QHBoxLayout()
        row_scene.addWidget(self.txt_image_scene)
        row_scene.addWidget(self.btn_image_scene)
        row_obj = QHBoxLayout()
        row_obj.addWidget(self.txt_image_to_find)
        row_obj.addWidget(btn_image_to_find)

        self.ck_draw_keypoints = QCheckBox("Отобразить маркеры")
        self.ck_draw_matching_lines = QCheckBox("Соединить подобные маркеры")
        for ck in (self.ck_draw_keypoints, self.ck_draw_matching_lines):
            ck.setChecked(True)
            ck.toggled.connect(self.on_options_change)
        self.button_video = QPushButton("Загрузить изображение")
        self.button_video.clicked.connect(self.button_video_click)
        btn_save = QPushButton("Сохранить результат")
        btn_save.clicked.connect(self.save_result)
        self.info = QLabel("")
        self.info.setWordWrap(True)

        panel = QVBoxLayout()
        panel.addWidget(src)
        panel.addSpacing(8)
        panel.addWidget(QLabel("Выберите изображение сцены:"))
        panel.addLayout(row_scene)
        panel.addWidget(QLabel("Выберите изображение объекта:"))
        panel.addLayout(row_obj)
        panel.addSpacing(8)
        panel.addWidget(self.ck_draw_keypoints)
        panel.addWidget(self.ck_draw_matching_lines)
        panel.addSpacing(8)
        panel.addWidget(self.button_video)
        panel.addWidget(btn_save)
        panel.addSpacing(8)
        panel.addWidget(self.info)
        panel.addStretch()
        panel_widget = QWidget()
        panel_widget.setLayout(panel)
        panel_widget.setFixedWidth(300)

        self.image_box_result = ImageView("Результат")
        layout = QHBoxLayout(self)
        layout.addWidget(panel_widget)
        layout.addWidget(self.image_box_result, 1)

    def _ask_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выберите изображение", "", IMAGE_FILTER)
        return path

    def choose_scene(self):
        path = self._ask_image()
        if path:
            self.txt_image_scene.setText(path)
            self._load_from_entries()

    def choose_object(self):
        path = self._ask_image()
        if path:
            self.txt_image_to_find.setText(path)
            if self._load_from_entries():
                self.info.setText(f"Ключевых точек на образце: {len(self.finder.kp_obj)}")

    def _load_from_entries(self):
        obj_path = self.txt_image_to_find.text().strip()
        if obj_path and obj_path != self._obj_path:
            img = read_image(obj_path) if os.path.isfile(obj_path) else None
            if img is None:
                QMessageBox.critical(self, "Ошибка", f"Не удалось открыть изображение объекта:\n{obj_path}")
                return False
            self.finder.set_object(img)
            self._obj_path = obj_path
        scene_path = self.txt_image_scene.text().strip()
        if self.rdo_image_file.isChecked() and scene_path and scene_path != self._scene_path:
            img = read_image(scene_path) if os.path.isfile(scene_path) else None
            if img is None:
                QMessageBox.critical(self, "Ошибка", f"Не удалось открыть изображение сцены:\n{scene_path}")
                return False
            self.img_scene = img
            self._scene_path = scene_path
        return True

    def on_source_change(self):
        self.stop_camera()
        file_mode = self.rdo_image_file.isChecked()
        self.button_video.setText("Загрузить изображение" if file_mode else "Загрузка видео")
        self.btn_image_scene.setEnabled(file_mode)
        self.txt_image_scene.setEnabled(file_mode)

    def on_options_change(self):
        if self.rdo_image_file.isChecked() and self.result is not None and self.img_scene is not None:
            self.process_frame(self.img_scene)

    def button_video_click(self):
        if not self._load_from_entries():
            return
        if self.finder.obj is None:
            QMessageBox.information(self, "Нет объекта", "Сначала выберите изображение объекта (кнопка «...»).")
            return
        if self.rdo_image_file.isChecked():
            if self.img_scene is None:
                QMessageBox.information(self, "Нет сцены", "Сначала выберите изображение сцены (кнопка «...»).")
                return
            self.run_count += 1
            self.process_frame(self.img_scene)
            self.info.setText(self.info.text() +
                              f"\n\nЗапуск №{self.run_count} в {time.strftime('%H:%M:%S')}")
        elif self.capture is None:
            self.start_camera()
        else:
            self.stop_camera()

    def start_camera(self):
        try:
            idx = int(self.index_of_camera.text())
        except ValueError:
            idx = 0
        cap = cv.VideoCapture(idx)
        if not cap.isOpened():
            QMessageBox.critical(self, "Ошибка", f"Не удалось открыть камеру №{idx}.\n"
                                 "На macOS разрешите доступ к камере для терминала/VS Code.")
            return
        cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
        self.capture = cap
        self.button_video.setText("Остановить видео")
        self.timer.start(0)

    def stop_camera(self):
        self.timer.stop()
        if self.capture is not None:
            self.capture.release()
            self.capture = None
            self.button_video.setText("Загрузка видео" if self.rdo_webcam.isChecked() else "Загрузить изображение")

    def camera_tick(self):
        if self.capture is None:
            return
        ok, frame = self.capture.read()
        if not ok:
            return
        if frame.shape[1] > 640:
            s = 640 / frame.shape[1]
            frame = cv.resize(frame, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
        self.process_frame(frame)

    def process_frame(self, scene):
        t0 = time.perf_counter()
        self.result, st = self.finder.process(scene, self.ck_draw_keypoints.isChecked(),
                                              self.ck_draw_matching_lines.isChecked())
        dt = time.perf_counter() - t0
        self.setWindowTitle(f"Процессорное время = {dt:.4f} с" + (f"  ({1 / dt:.1f} кадр/с)" if self.capture else ""))
        self.info.setText(f"Ключевых точек: сцена {st['kp_scene']}, образец {st['kp_obj']}\n"
                          f"Совпадений после фильтрации: {st['matches']}\n"
                          f"Объект {'НАЙДЕН' if st['found'] else 'не найден'}")
        self.image_box_result.set_image(self.result)

    def save_result(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить результат", "result.jpg", "JPEG (*.jpg);;PNG (*.png)")
        if path:
            save_image(path, self.result)

    def closeEvent(self, event):
        self.stop_camera()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = LWForm()
    window.show()
    sys.exit(app.exec())
