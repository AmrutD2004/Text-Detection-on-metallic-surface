# main_ui.py
import os
import sys
import glob
import time
import cv2
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QLabel, QPushButton, QComboBox, QDoubleSpinBox, QSpinBox, 
    QCheckBox, QGroupBox, QFormLayout, QFileDialog, QMessageBox,
    QFrame, QScrollArea
)
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QSize
from PyQt5.QtCore import QSettings


# ---------------- CONFIG ----------------
CROP_DIR = "crops"
os.makedirs(CROP_DIR, exist_ok=True)

IMG_SIZE = 64
LETTER_MODEL_PATH = "letter_model3.h5"


# ---------------- LETTER MODEL LOADER ----------------
def load_letter_model(path):
    if not os.path.exists(path):
        return None
    return load_model(path)


def predict_letter(model, crop):
    if model is None:
        return "?"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    norm = resized.astype(np.float32) / 255.0
    norm = np.expand_dims(norm, axis=(0, -1))
    pred = model.predict(norm, verbose=0)[0]
    cls = int(np.argmax(pred))
    return "C" if cls == 0 else "T"


# ---------------- VIDEO WORKER THREAD ----------------
class VideoWorker(QThread):
    frame_signal = pyqtSignal(QImage)
    stats_signal = pyqtSignal(str, str)  # object_count, fps
    error_signal = pyqtSignal(str)
    running_signal = pyqtSignal(bool)

    def __init__(self, source, model_path, letter_model, 
                 conf_thresh=0.65, iou_thresh=0.5, 
                 target_res=None, save_crops=False):
        super().__init__()
        self.source = source
        self.model_path = model_path
        self.letter_model = letter_model
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.target_res = target_res
        self.save_crops = save_crops
        
        self._running = True
        self._paused = False
        self.cap = None
        self.source_type = None
        self.imgs_list = []
        self.crop_index = 0
        self.MAX_CROPS = 100
        self.frame_rate_buffer = []

    def set_params(self, conf_thresh=None, iou_thresh=None, 
                   target_res=None, save_crops=None):
        if conf_thresh is not None:
            self.conf_thresh = conf_thresh
        if iou_thresh is not None:
            self.iou_thresh = iou_thresh
        if target_res is not None:
            self.target_res = target_res
        if save_crops is not None:
            self.save_crops = save_crops

    def parse_source(self):
        img_ext = ['.jpg','.jpeg','.png','.bmp']
        vid_ext = ['.avi','.mov','.mp4','.mkv','.wmv']
        
        if os.path.isdir(self.source):
            self.source_type = 'folder'
        elif os.path.isfile(self.source):
            _, ext = os.path.splitext(self.source)
            if ext.lower() in img_ext:
                self.source_type = 'image'
            elif ext.lower() in vid_ext:
                self.source_type = 'video'
            else:
                return False
        elif self.source.startswith('http') or self.source.startswith('rtsp://'):
            self.source_type = 'stream'
        elif self.source.isdigit() or self.source.startswith('usb'):
            self.source_type = 'usb'
        else:
            return False
        return True

    def init_source(self):
        if not self.parse_source():
            self.error_signal.emit("Invalid source path/format")
            return False
            
        if self.source_type in ['image', 'folder']:
            if self.source_type == 'image':
                self.imgs_list = [self.source]
            else:
                self.imgs_list = [
                    f for f in glob.glob(os.path.join(self.source, '*')) 
                    if os.path.splitext(f)[1].lower() in ['.jpg','.jpeg','.png','.bmp']
                ]
        else:
            src = self.source
            if src.startswith('usb'):
                src = int(src[3:])
            elif src.isdigit():
                src = int(src)
            self.cap = cv2.VideoCapture(src)
            if not self.cap.isOpened():
                self.error_signal.emit(f"Cannot open video source: {self.source}")
                return False
        return True

    def stop(self):
        self._running = False
        self._paused = False
        self.wait()

    def pause(self, val):
        self._paused = val

    def run(self):
        self.running_signal.emit(True)
        
        # Load YOLO model
        if not os.path.exists(self.model_path):
            self.error_signal.emit(f"YOLO model not found: {self.model_path}")
            self.running_signal.emit(False)
            return
            
        model = YOLO(self.model_path, task='detect')
        labels = model.names
        
        if not self.init_source():
            self.running_signal.emit(False)
            return

        avg_fps = 0
        
        while self._running:
            if self._paused:
                time.sleep(0.1)
                continue
                
            t_start = time.perf_counter()
            
            # Get frame
            if self.source_type in ['image', 'folder']:
                if not self.imgs_list:
                    break
                frame = cv2.imread(self.imgs_list.pop(0))
                if frame is None:
                    continue
            else:
                ret, frame = self.cap.read()
                if not ret:
                    if self.source_type == 'video':
                        break
                    time.sleep(0.01)
                    continue

            # Resize if needed
            if self.target_res:
                frame = cv2.resize(frame, self.target_res)

            # Run inference
            results = model(frame, conf=self.conf_thresh, iou=self.iou_thresh, verbose=False)
            detections = results[0].boxes

            object_count = 0
            for det in detections:
                xmin, ymin, xmax, ymax = det.xyxy.cpu().numpy().squeeze().astype(int)
                classidx = int(det.cls.item())
                classname = labels[classidx]
                conf = det.conf.item()

                if classname != "inner_circle" or conf < 0.7:
                    continue

                crop = frame[ymin:ymax, xmin:xmax].copy()
                if crop.size == 0:
                    continue

                letter = predict_letter(self.letter_model, crop)

                # Draw on frame
                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 255), 2)
                cv2.putText(frame, f"{letter} ({int(conf*100)}%)",
                            (xmin, max(ymin-10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                object_count += 1

                # Save crop if enabled
                if self.save_crops and self.crop_index < self.MAX_CROPS:
                    cv2.imwrite(os.path.join(CROP_DIR, f"crop_{self.crop_index:05d}.jpg"), crop)
                    self.crop_index += 1

            # Overlay stats
            cv2.putText(frame, f'Objects: {object_count}', (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # Convert to QImage for PyQt
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            bytes_per_line = ch * w
            qt_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.frame_signal.emit(qt_img)

            # Calculate FPS
            t_stop = time.perf_counter()
            fps = 1 / (t_stop - t_start) if (t_stop - t_start) > 0 else 0
            self.frame_rate_buffer.append(fps)
            if len(self.frame_rate_buffer) > 30:
                self.frame_rate_buffer.pop(0)
            avg_fps = np.mean(self.frame_rate_buffer)
            
            self.stats_signal.emit(str(object_count), f"{avg_fps:.1f}")

            # Allow UI updates
            self.msleep(1)

        # Cleanup
        if self.cap:
            self.cap.release()
        self.running_signal.emit(False)


# ---------------- MAIN WINDOW ----------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🎯 YOLO + Letter Recognition")
        self.setMinimumSize(1100, 700)
        
        # Settings persistence
        self.settings = QSettings("MyCompany", "YOLOLetterApp")
        
        # Load letter model
        self.letter_model = load_letter_model(LETTER_MODEL_PATH)
        if self.letter_model is None:
            QMessageBox.warning(self, "Warning", 
                f"Letter model '{LETTER_MODEL_PATH}' not found.\nLetter classification will be disabled.")
        
        self.worker = None
        self.init_ui()
        self.load_settings()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        
        # ===== LEFT: Video Display =====
        video_group = QGroupBox("📹 Live Feed")
        video_layout = QVBoxLayout(video_group)
        
        self.video_label = QLabel("Click 'Start' to begin")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background: #1a1a2e; color: #888;")
        self.video_label.setMinimumSize(640, 480)
        video_layout.addWidget(self.video_label)
        
        # Stats bar
        stats_layout = QHBoxLayout()
        self.lbl_objects = QLabel("Objects: 0")
        self.lbl_fps = QLabel("FPS: 0.0")
        self.lbl_status = QLabel("Status: Idle")
        self.lbl_status.setStyleSheet("color: #88cc88;")
        
        for lbl in [self.lbl_objects, self.lbl_fps, self.lbl_status]:
            lbl.setFont(QFont("Consolas", 10))
            stats_layout.addWidget(lbl)
        stats_layout.addStretch()
        video_layout.addLayout(stats_layout)
        
        # Control buttons
        btn_layout = QHBoxLayout()
        self.btn_start = QPushButton("▶ Start")
        self.btn_pause = QPushButton("⏸ Pause")
        self.btn_stop = QPushButton("⏹ Stop")
        self.btn_browse = QPushButton("📁 Browse Source")
        
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        
        for btn in [self.btn_start, self.btn_pause, self.btn_stop, self.btn_browse]:
            btn.setFixedHeight(35)
        self.btn_browse.setFixedWidth(120)
        
        btn_layout.addWidget(self.btn_browse)
        btn_layout.addStretch()
        btn_layout.addWidget(self.btn_start)
        btn_layout.addWidget(self.btn_pause)
        btn_layout.addWidget(self.btn_stop)
        video_layout.addLayout(btn_layout)
        
        main_layout.addWidget(video_group, stretch=3)
        
        # ===== RIGHT: Parameters Panel =====
        params_scroll = QScrollArea()
        params_scroll.setWidgetResizable(True)
        params_scroll.setFixedWidth(320)
        params_widget = QWidget()
        params_layout = QVBoxLayout(params_widget)
        
        # Model Path
        model_group = QGroupBox("🤖 Model Settings")
        model_form = QFormLayout()
        self.edt_model = QLineEdit(self.settings.value("model_path", "yolo_model.pt"))
        self.edt_model.setPlaceholderText("path/to/model.pt")
        btn_load_model = QPushButton("Browse")
        btn_load_model.clicked.connect(self.browse_model)
        model_row = QHBoxLayout()
        model_row.addWidget(self.edt_model)
        model_row.addWidget(btn_load_model)
        model_form.addRow("YOLO Model:", model_row)
        model_group.setLayout(model_form)
        params_layout.addWidget(model_group)
        
        # Source Settings
        source_group = QGroupBox("📥 Input Source")
        source_form = QFormLayout()
        self.edt_source = QLineEdit(self.settings.value("source", "0"))
        self.edt_source.setPlaceholderText("0 (usb), rtsp://..., video.mp4, folder/")
        btn_browse_src = QPushButton("Browse")
        btn_browse_src.clicked.connect(self.browse_source)
        src_row = QHBoxLayout()
        src_row.addWidget(self.edt_source)
        src_row.addWidget(btn_browse_src)
        source_form.addRow("Source:", src_row)
        
        self.cbo_res = QComboBox()
        self.cbo_res.addItems(["Original", "640x480", "800x600", "1280x720", "1920x1080"])
        saved_res = self.settings.value("resolution", "Original")
        idx = self.cbo_res.findText(saved_res)
        if idx >= 0:
            self.cbo_res.setCurrentIndex(idx)
        source_form.addRow("Resolution:", self.cbo_res)
        source_group.setLayout(source_form)
        params_layout.addWidget(source_group)
        
        # Detection Parameters
        det_group = QGroupBox("🎯 Detection Params")
        det_form = QFormLayout()
        
        self.spn_conf = QDoubleSpinBox()
        self.spn_conf.setRange(0.1, 0.99)
        self.spn_conf.setSingleStep(0.05)
        self.spn_conf.setValue(float(self.settings.value("conf_thresh", 0.65)))
        det_form.addRow("Conf. Threshold:", self.spn_conf)
        
        self.spn_iou = QDoubleSpinBox()
        self.spn_iou.setRange(0.1, 0.99)
        self.spn_iou.setSingleStep(0.05)
        self.spn_iou.setValue(float(self.settings.value("iou_thresh", 0.5)))
        det_form.addRow("IOU Threshold:", self.spn_iou)
        
        det_group.setLayout(det_form)
        params_layout.addWidget(det_group)
        
        # Options
        opt_group = QGroupBox("⚙️ Options")
        opt_layout = QVBoxLayout()
        
        self.chk_save_crops = QCheckBox("Save detected crops (max 100)")
        self.chk_save_crops.setChecked(self.settings.value("save_crops", "false") == "true")
        opt_layout.addWidget(self.chk_save_crops)
        
        self.chk_inner_only = QCheckBox("Detect only 'inner_circle' class")
        self.chk_inner_only.setChecked(True)
        self.chk_inner_only.setEnabled(False)  # Hardcoded in logic
        opt_layout.addWidget(self.chk_inner_only)
        
        opt_group.setLayout(opt_layout)
        params_layout.addWidget(opt_group)
        
        params_layout.addStretch()
        
        # Apply button
        self.btn_apply = QPushButton("💾 Apply Parameters")
        self.btn_apply.clicked.connect(self.apply_params)
        self.btn_apply.setStyleSheet("QPushButton { background: #4a69bd; color: white; font-weight: bold; }")
        self.btn_apply.setFixedHeight(40)
        params_layout.addWidget(self.btn_apply)
        
        params_scroll.setWidget(params_widget)
        main_layout.addWidget(params_scroll, stretch=1)
        
        # ===== Connect Signals =====
        self.btn_start.clicked.connect(self.start_video)
        self.btn_pause.clicked.connect(self.pause_video)
        self.btn_stop.clicked.connect(self.stop_video)
        self.btn_browse.clicked.connect(self.browse_source)
        
        # Status style
        self.lbl_status.setStyleSheet("color: #ff6b6b; font-weight: bold;")

    def browse_model(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select YOLO Model", "", 
                                              "YOLO Models (*.pt *.onnx);;All Files (*)")
        if path:
            self.edt_model.setText(path)

    def browse_source(self):
        # Smart browse: let user pick file or enter camera index
        options = QFileDialog.Options()
        path, _ = QFileDialog.getOpenFileName(self, "Select Source", "", 
            "Videos (*.mp4 *.avi *.mov *.mkv);;Images (*.jpg *.jpeg *.png);;All Files (*)", options=options)
        if path:
            self.edt_source.setText(path)
        else:
            # User cancelled - could be camera index
            cam_idx, ok = QInputDialog.getText(self, "Camera Index", 
                "Enter camera index (e.g., 0 for default webcam):")
            if ok and cam_idx:
                self.edt_source.setText(cam_idx)

    def get_resolution(self):
        res_text = self.cbo_res.currentText()
        if res_text == "Original":
            return None
        w, h = map(int, res_text.split('x'))
        return (w, h)

    def apply_params(self):
        """Update worker parameters if running"""
        if self.worker and self.worker.isRunning():
            self.worker.set_params(
                conf_thresh=self.spn_conf.value(),
                iou_thresh=self.spn_iou.value(),
                target_res=self.get_resolution(),
                save_crops=self.chk_save_crops.isChecked()
            )
            self.lbl_status.setText("Status: Params updated ✓")
            self.lbl_status.setStyleSheet("color: #88cc88;")
        else:
            self.lbl_status.setText("Status: Start video to apply params")
            self.lbl_status.setStyleSheet("color: #ffa502;")

    def start_video(self):
        model_path = self.edt_model.text().strip()
        source = self.edt_source.text().strip()
        
        if not model_path or not os.path.exists(model_path):
            QMessageBox.critical(self, "Error", "Please select a valid YOLO model file.")
            return
        if not source:
            QMessageBox.critical(self, "Error", "Please specify an input source.")
            return
            
        # Save settings
        self.settings.setValue("model_path", model_path)
        self.settings.setValue("source", source)
        self.settings.setValue("resolution", self.cbo_res.currentText())
        self.settings.setValue("conf_thresh", self.spn_conf.value())
        self.settings.setValue("iou_thresh", self.spn_iou.value())
        self.settings.setValue("save_crops", str(self.chk_save_crops.isChecked()))
        
        # Stop existing worker
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait()
            
        # Create and start new worker
        self.worker = VideoWorker(
            source=source,
            model_path=model_path,
            letter_model=self.letter_model,
            conf_thresh=self.spn_conf.value(),
            iou_thresh=self.spn_iou.value(),
            target_res=self.get_resolution(),
            save_crops=self.chk_save_crops.isChecked()
        )
        
        self.worker.frame_signal.connect(self.update_frame)
        self.worker.stats_signal.connect(self.update_stats)
        self.worker.error_signal.connect(self.show_error)
        self.worker.running_signal.connect(self.on_running_changed)
        
        self.worker.start()
        self.lbl_status.setText("Status: Running...")
        self.lbl_status.setStyleSheet("color: #88cc88;")

    def pause_video(self):
        if self.worker and self.worker.isRunning():
            is_paused = self.btn_pause.text() == "⏸ Pause"
            self.worker.pause(is_paused)
            self.btn_pause.setText("▶ Resume" if is_paused else "⏸ Pause")
            self.lbl_status.setText("Status: Paused" if is_paused else "Status: Running...")

    def stop_video(self):
        if self.worker:
            self.worker.stop()
            self.worker.wait()
        self.video_label.clear()
        self.video_label.setText("Click 'Start' to begin")
        self.video_label.setStyleSheet("background: #1a1a2e; color: #888;")
        self.lbl_objects.setText("Objects: 0")
        self.lbl_fps.setText("FPS: 0.0")
        self.lbl_status.setText("Status: Stopped")
        self.lbl_status.setStyleSheet("color: #ff6b6b;")
        self.btn_start.setEnabled(True)
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.btn_pause.setText("⏸ Pause")

    def update_frame(self, qimg):
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pixmap)

    def update_stats(self, obj_count, fps):
        self.lbl_objects.setText(f"Objects: {obj_count}")
        self.lbl_fps.setText(f"FPS: {fps}")

    def show_error(self, msg):
        QMessageBox.critical(self, "Error", msg)
        self.lbl_status.setText(f"Status: Error")
        self.lbl_status.setStyleSheet("color: #ff6b6b;")

    def on_running_changed(self, running):
        self.btn_start.setEnabled(not running)
        self.btn_pause.setEnabled(running)
        self.btn_stop.setEnabled(running)
        if not running and self.worker:
            avg_fps = np.mean(self.worker.frame_rate_buffer) if self.worker.frame_rate_buffer else 0
            self.lbl_status.setText(f"Status: Finished (Avg FPS: {avg_fps:.2f})")

    def load_settings(self):
        # Window geometry
        geom = self.settings.value("geometry")
        if geom:
            self.restoreGeometry(geom)

    def closeEvent(self, event):
        # Save settings
        self.settings.setValue("geometry", self.saveGeometry())
        # Stop worker
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait()
        event.accept()


# For QLineEdit import
from PyQt5.QtWidgets import QLineEdit, QInputDialog


# ---------------- MAIN ----------------
if __name__ == "__main__":
    # Enable high-DPI scaling
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    
    # Optional dark-ish palette
    from PyQt5.QtGui import QPalette, QColor
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(30, 30, 46))
    palette.setColor(QPalette.WindowText, QColor(220, 220, 255))
    palette.setColor(QPalette.Base, QColor(45, 45, 65))
    palette.setColor(QPalette.AlternateBase, QColor(55, 55, 75))
    palette.setColor(QPalette.Text, QColor(220, 220, 255))
    palette.setColor(QPalette.Button, QColor(45, 45, 65))
    palette.setColor(QPalette.ButtonText, QColor(220, 220, 255))
    palette.setColor(QPalette.Highlight, QColor(74, 105, 189))
    palette.setColor(QPalette.HighlightedText, Qt.white)
    app.setPalette(palette)
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec_())