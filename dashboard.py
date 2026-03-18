import os
import sys
import glob
import time
import threading

import cv2
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QSlider, QComboBox, QFileDialog, QHBoxLayout, QVBoxLayout,
    QFrame, QSizePolicy, QLineEdit, QCheckBox, QGroupBox,
    QScrollArea, QGridLayout, QSpacerItem, QProgressBar
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QSize
from PyQt5.QtGui import QImage, QPixmap, QFont, QColor, QPalette, QIcon, QPainter, QLinearGradient

# ─── Lazy imports for heavy models ───────────────────────────────────────────
try:
    from ultralytics import YOLO
    from tensorflow.keras.models import load_model
    MODELS_AVAILABLE = True
except ImportError:
    MODELS_AVAILABLE = False

IMG_SIZE   = 64
CROP_DIR   = "crops"
os.makedirs(CROP_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  INFERENCE THREAD
# ═══════════════════════════════════════════════════════════════════════════════
class InferenceThread(QThread):
    frame_ready   = pyqtSignal(np.ndarray, int, float)   # frame, count, fps
    error_signal  = pyqtSignal(str)
    finished_sig  = pyqtSignal()

    def __init__(self, yolo_model, letter_model, source, source_type,
                 conf_thresh, iou_thresh, resize, resW, resH,
                 save_crops, max_crops, parent=None):
        super().__init__(parent)
        self.yolo_model   = yolo_model
        self.letter_model = letter_model
        self.source       = source
        self.source_type  = source_type
        self.conf_thresh  = conf_thresh
        self.iou_thresh   = iou_thresh
        self.resize       = resize
        self.resW, self.resH = resW, resH
        self.save_crops   = save_crops
        self.max_crops    = max_crops
        self._running     = True
        self.crop_index   = 0

    def predict_letter(self, crop):
        gray    = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
        norm    = resized.astype(np.float32) / 255.0
        norm    = np.expand_dims(norm, axis=(0, -1))
        pred    = self.letter_model.predict(norm, verbose=0)[0]
        cls     = int(np.argmax(pred))
        return "C" if cls == 0 else "T"

    def stop(self):
        self._running = False

    def run(self):
        labels = self.yolo_model.names
        fps_buffer = []

        # ── open source ──
        if self.source_type in ('image', 'folder'):
            if self.source_type == 'image':
                imgs = [self.source]
            else:
                exts = ('.jpg', '.jpeg', '.png', '.bmp')
                imgs = [f for f in glob.glob(self.source + '/*')
                        if os.path.splitext(f)[1].lower() in exts]
            cap = None
        else:
            imgs = []
            cap  = cv2.VideoCapture(self.source if self.source_type != 'usb'
                                    else int(self.source))

        while self._running:
            t0 = time.perf_counter()

            if self.source_type in ('image', 'folder'):
                if not imgs:
                    break
                frame = cv2.imread(imgs.pop(0))
                if frame is None:
                    continue
            else:
                ret, frame = cap.read()
                if not ret:
                    break

            if self.resize:
                frame = cv2.resize(frame, (self.resW, self.resH))

            results    = self.yolo_model(frame, conf=self.conf_thresh,
                                         iou=self.iou_thresh, verbose=False)
            detections = results[0].boxes
            count      = 0

            for det in detections:
                xmin, ymin, xmax, ymax = det.xyxy.cpu().numpy().squeeze().astype(int)
                classidx  = int(det.cls.item())
                classname = labels[classidx]
                conf      = det.conf.item()

                if classname != "inner_circle" or conf < 0.7:
                    continue

                crop = frame[ymin:ymax, xmin:xmax].copy()
                if crop.size == 0:
                    continue

                letter = self.predict_letter(crop)
                count += 1

                # draw bounding box
                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 230, 255), 2)
                cv2.putText(frame, f"{letter} ({int(conf*100)}%)",
                            (xmin, max(ymin - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 60, 255), 2)

                if self.save_crops and self.crop_index < self.max_crops:
                    cv2.imwrite(os.path.join(CROP_DIR,
                                             f"crop_{self.crop_index:05d}.jpg"), crop)
                    self.crop_index += 1

            elapsed = time.perf_counter() - t0
            fps_buffer.append(1 / max(elapsed, 1e-6))
            if len(fps_buffer) > 30:
                fps_buffer.pop(0)
            avg_fps = float(np.mean(fps_buffer))

            self.frame_ready.emit(frame, count, avg_fps)

        if cap:
            cap.release()
        self.finished_sig.emit()


# ═══════════════════════════════════════════════════════════════════════════════
#  STYLED WIDGETS
# ═══════════════════════════════════════════════════════════════════════════════
DARK_BG      = "#0d0f14"
PANEL_BG     = "#13161e"
CARD_BG      = "#1a1e2a"
ACCENT       = "#00e5ff"
ACCENT2      = "#7b2fff"
TEXT_PRI     = "#e8eaf0"
TEXT_SEC     = "#7a8099"
BORDER       = "#252a38"
SUCCESS      = "#00e096"
WARN         = "#ffb300"
DANGER       = "#ff3d5a"

GLOBAL_QSS = f"""
QMainWindow, QWidget {{
    background: {DARK_BG};
    color: {TEXT_PRI};
    font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
}}
QLabel {{
    color: {TEXT_PRI};
}}
QGroupBox {{
    border: 1px solid {BORDER};
    border-radius: 10px;
    margin-top: 14px;
    padding: 12px 10px 10px 10px;
    background: {CARD_BG};
    font-weight: 600;
    font-size: 12px;
    color: {ACCENT};
    letter-spacing: 1px;
    text-transform: uppercase;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 6px;
    background: {CARD_BG};
    color: {ACCENT};
}}
QPushButton {{
    border-radius: 8px;
    padding: 9px 18px;
    font-size: 13px;
    font-weight: 600;
    border: none;
    background: {ACCENT2};
    color: #fff;
    letter-spacing: 0.5px;
}}
QPushButton:hover {{
    background: #9550ff;
}}
QPushButton:pressed {{
    background: #5e1fcc;
}}
QPushButton:disabled {{
    background: #2a2f40;
    color: {TEXT_SEC};
}}
QLineEdit {{
    background: {DARK_BG};
    border: 1px solid {BORDER};
    border-radius: 7px;
    padding: 7px 10px;
    color: {TEXT_PRI};
    font-size: 12px;
}}
QLineEdit:focus {{
    border: 1px solid {ACCENT};
}}
QComboBox {{
    background: {DARK_BG};
    border: 1px solid {BORDER};
    border-radius: 7px;
    padding: 7px 10px;
    color: {TEXT_PRI};
    font-size: 12px;
    min-width: 120px;
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
}}
QComboBox QAbstractItemView {{
    background: {CARD_BG};
    border: 1px solid {BORDER};
    selection-background-color: {ACCENT2};
    color: {TEXT_PRI};
    padding: 4px;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {BORDER};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {ACCENT};
    width: 14px; height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}
QSlider::sub-page:horizontal {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 {ACCENT2}, stop:1 {ACCENT});
    border-radius: 2px;
}}
QCheckBox {{
    color: {TEXT_PRI};
    font-size: 12px;
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 16px; height: 16px;
    border-radius: 4px;
    border: 1px solid {BORDER};
    background: {DARK_BG};
}}
QCheckBox::indicator:checked {{
    background: {ACCENT2};
    border: 1px solid {ACCENT2};
}}
QScrollArea {{
    border: none;
    background: transparent;
}}
QProgressBar {{
    border: none;
    border-radius: 4px;
    background: {BORDER};
    height: 6px;
    text-align: center;
    color: transparent;
}}
QProgressBar::chunk {{
    border-radius: 4px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 {ACCENT2}, stop:1 {ACCENT});
}}
"""

def accent_btn(text, color=ACCENT):
    btn = QPushButton(text)
    btn.setStyleSheet(f"""
        QPushButton {{
            background: transparent;
            border: 1.5px solid {color};
            border-radius: 8px;
            padding: 8px 16px;
            color: {color};
            font-weight: 600;
            font-size: 12px;
        }}
        QPushButton:hover {{
            background: {color}22;
        }}
        QPushButton:pressed {{
            background: {color}44;
        }}
        QPushButton:disabled {{
            border-color: {BORDER};
            color: {TEXT_SEC};
        }}
    """)
    return btn

def stat_card(label_text, value_text="—", accent=ACCENT):
    card = QFrame()
    card.setStyleSheet(f"""
        QFrame {{
            background: {CARD_BG};
            border: 1px solid {BORDER};
            border-radius: 10px;
        }}
    """)
    layout = QVBoxLayout(card)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(4)

    lbl = QLabel(label_text)
    lbl.setStyleSheet(f"color:{TEXT_SEC}; font-size:10px; font-weight:600; letter-spacing:1px; border:none;")
    val = QLabel(value_text)
    val.setObjectName("statval")
    val.setStyleSheet(f"color:{accent}; font-size:22px; font-weight:700; border:none;")
    layout.addWidget(lbl)
    layout.addWidget(val)
    return card, val


# ═══════════════════════════════════════════════════════════════════════════════
#  NAVBAR
# ═══════════════════════════════════════════════════════════════════════════════
class NavBar(QFrame):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(60)
        self.setStyleSheet(f"""
            QFrame {{
                background: {PANEL_BG};
                border-bottom: 1px solid {BORDER};
            }}
        """)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(24, 0, 24, 0)

        # logo / title
        dot = QLabel("◈")
        dot.setStyleSheet(f"color:{ACCENT}; font-size:20px; border:none;")
        title = QLabel("DETECT<span style='color:{ACCENT};'>LENS</span>")
        title.setTextFormat(Qt.RichText)
        title.setStyleSheet(f"color:{TEXT_PRI}; font-size:18px; font-weight:800; letter-spacing:2px; border:none;")
        sub = QLabel("  Text Detection Suite")
        sub.setStyleSheet(f"color:{TEXT_SEC}; font-size:11px; border:none;")

        lay.addWidget(dot)
        lay.addWidget(title)
        lay.addWidget(sub)
        lay.addStretch()

        # status pill
        self.status_pill = QLabel("● IDLE")
        self.status_pill.setStyleSheet(f"""
            color: {TEXT_SEC}; font-size: 11px; font-weight: 600;
            background: {DARK_BG}; border-radius: 12px;
            padding: 4px 12px; border: 1px solid {BORDER};
        """)
        lay.addWidget(self.status_pill)

    def set_status(self, state: str):
        colors = {"IDLE": TEXT_SEC, "RUNNING": SUCCESS, "ERROR": DANGER, "LOADING": WARN}
        c = colors.get(state, TEXT_SEC)
        self.status_pill.setText(f"● {state}")
        self.status_pill.setStyleSheet(f"""
            color: {c}; font-size: 11px; font-weight: 600;
            background: {c}18; border-radius: 12px;
            padding: 4px 12px; border: 1px solid {c}55;
        """)


# ═══════════════════════════════════════════════════════════════════════════════
#  PARAMETER PANEL
# ═══════════════════════════════════════════════════════════════════════════════
class ParamPanel(QScrollArea):
    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFixedWidth(300)
        self.setStyleSheet("background: transparent; border: none;")

        container = QWidget()
        container.setStyleSheet(f"background: {PANEL_BG};")
        vlay = QVBoxLayout(container)
        vlay.setContentsMargins(12, 14, 12, 14)
        vlay.setSpacing(14)

        # ── Model paths ──────────────────────────────────────────────────────
        grp_model = QGroupBox("Models")
        g1 = QVBoxLayout(grp_model)
        g1.setSpacing(8)

        g1.addWidget(self._label("YOLO Model (.pt)"))
        self.yolo_path = QLineEdit()
        self.yolo_path.setPlaceholderText("No model loaded…")
        self.yolo_browse = accent_btn("Browse", ACCENT2)
        row = QHBoxLayout(); row.addWidget(self.yolo_path); row.addWidget(self.yolo_browse)
        g1.addLayout(row)

        g1.addWidget(self._label("Letter Model (.h5)"))
        self.letter_path = QLineEdit("letter_model.h5")
        self.letter_browse = accent_btn("Browse", ACCENT2)
        row2 = QHBoxLayout(); row2.addWidget(self.letter_path); row2.addWidget(self.letter_browse)
        g1.addLayout(row2)

        vlay.addWidget(grp_model)

        # ── Source ───────────────────────────────────────────────────────────
        grp_src = QGroupBox("Source")
        g2 = QVBoxLayout(grp_src)
        g2.setSpacing(8)

        self.src_type = QComboBox()
        self.src_type.addItems(["USB Camera", "Video File", "Image", "Folder", "RTSP / IP"])
        g2.addWidget(self._label("Source Type"))
        g2.addWidget(self.src_type)

        g2.addWidget(self._label("Camera Index / Path"))
        self.src_input = QLineEdit("0")
        self.src_browse = accent_btn("Browse", ACCENT)
        row3 = QHBoxLayout(); row3.addWidget(self.src_input); row3.addWidget(self.src_browse)
        g2.addLayout(row3)

        vlay.addWidget(grp_src)

        # ── Detection ────────────────────────────────────────────────────────
        grp_det = QGroupBox("Detection")
        g3 = QVBoxLayout(grp_det)
        g3.setSpacing(10)

        self.conf_label = QLabel("Confidence Threshold: 0.65")
        self.conf_label.setStyleSheet(f"color:{TEXT_SEC}; font-size:11px; border:none;")
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(1, 99); self.conf_slider.setValue(65)
        self.conf_slider.valueChanged.connect(
            lambda v: self.conf_label.setText(f"Confidence Threshold: {v/100:.2f}"))

        self.iou_label = QLabel("IoU Threshold: 0.50")
        self.iou_label.setStyleSheet(f"color:{TEXT_SEC}; font-size:11px; border:none;")
        self.iou_slider = QSlider(Qt.Horizontal)
        self.iou_slider.setRange(1, 99); self.iou_slider.setValue(50)
        self.iou_slider.valueChanged.connect(
            lambda v: self.iou_label.setText(f"IoU Threshold: {v/100:.2f}"))

        for w in [self.conf_label, self.conf_slider, self.iou_label, self.iou_slider]:
            g3.addWidget(w)

        vlay.addWidget(grp_det)

        # ── Resolution ───────────────────────────────────────────────────────
        grp_res = QGroupBox("Resolution")
        g4 = QVBoxLayout(grp_res)
        g4.setSpacing(8)

        self.res_enable = QCheckBox("Override Resolution")
        g4.addWidget(self.res_enable)

        row4 = QHBoxLayout()
        self.res_w = QLineEdit("640"); self.res_w.setFixedWidth(70)
        self.res_h = QLineEdit("480"); self.res_h.setFixedWidth(70)
        row4.addWidget(QLabel("W")); row4.addWidget(self.res_w)
        row4.addWidget(QLabel("×"))
        row4.addWidget(QLabel("H")); row4.addWidget(self.res_h)
        row4.addStretch()
        for lbl in [row4.itemAt(0).widget(), row4.itemAt(2).widget(), row4.itemAt(3).widget()]:
            if lbl:
                lbl.setStyleSheet(f"color:{TEXT_SEC}; font-size:11px; border:none;")
        g4.addLayout(row4)
        vlay.addWidget(grp_res)

        # ── Crops ────────────────────────────────────────────────────────────
        grp_crops = QGroupBox("Dataset Crops")
        g5 = QVBoxLayout(grp_crops)
        g5.setSpacing(8)

        self.save_crops = QCheckBox("Save Crops")
        g5.addWidget(self.save_crops)

        g5.addWidget(self._label("Max Crops"))
        self.max_crops = QLineEdit("100")
        g5.addWidget(self.max_crops)
        vlay.addWidget(grp_crops)

        vlay.addStretch()
        self.setWidget(container)

    @staticmethod
    def _label(txt):
        l = QLabel(txt)
        l.setStyleSheet(f"color:{TEXT_SEC}; font-size:10px; font-weight:600; letter-spacing:0.8px; border:none;")
        return l

    @property
    def conf_thresh(self):  return self.conf_slider.value() / 100
    @property
    def iou_thresh(self):   return self.iou_slider.value() / 100


# ═══════════════════════════════════════════════════════════════════════════════
#  CAMERA VIEW
# ═══════════════════════════════════════════════════════════════════════════════
class CameraView(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(640, 480)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet(f"""
            background: {DARK_BG};
            border: 1px solid {BORDER};
            border-radius: 12px;
            color: {TEXT_SEC};
            font-size: 14px;
        """)
        self.setText("No feed active\nLoad a model and press Start")
        self._placeholder = True

    def update_frame(self, frame: np.ndarray):
        self._placeholder = False
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qi   = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix  = QPixmap.fromImage(qi).scaled(
            self.width(), self.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(pix)

    def show_placeholder(self, msg="No feed active\nLoad a model and press Start"):
        self._placeholder = True
        self.clear()
        self.setText(msg)


# ═══════════════════════════════════════════════════════════════════════════════
#  RESULTS / LOG PANEL
# ═══════════════════════════════════════════════════════════════════════════════
class ResultsPanel(QFrame):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(160)
        self.setStyleSheet(f"""
            QFrame {{
                background: {PANEL_BG};
                border-top: 1px solid {BORDER};
            }}
        """)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(18, 12, 18, 12)
        outer.setSpacing(16)

        # stat cards
        self.card_det, self.val_det = stat_card("DETECTIONS", "0", ACCENT)
        self.card_fps, self.val_fps = stat_card("FPS", "—", SUCCESS)
        self.card_conf, self.val_conf = stat_card("CONF THRESH", "—", ACCENT2)
        self.card_iou, self.val_iou  = stat_card("IoU THRESH", "—", WARN)

        for c in [self.card_det, self.card_fps, self.card_conf, self.card_iou]:
            c.setFixedWidth(130)
            outer.addWidget(c)

        # log area
        log_frame = QFrame()
        log_frame.setStyleSheet(f"""
            QFrame {{
                background: {CARD_BG};
                border: 1px solid {BORDER};
                border-radius: 10px;
            }}
        """)
        llay = QVBoxLayout(log_frame)
        llay.setContentsMargins(12, 8, 12, 8)
        llay.setSpacing(4)

        log_title = QLabel("ACTIVITY LOG")
        log_title.setStyleSheet(f"color:{TEXT_SEC}; font-size:9px; font-weight:700; letter-spacing:1.5px; border:none;")
        llay.addWidget(log_title)

        self.log_label = QLabel("Ready. Configure parameters and press Start.")
        self.log_label.setStyleSheet(f"color:{TEXT_PRI}; font-size:11px; border:none;")
        self.log_label.setWordWrap(True)
        llay.addWidget(self.log_label)
        llay.addStretch()

        outer.addWidget(log_frame, stretch=1)

    def update_stats(self, count, fps, conf, iou):
        self.val_det.setText(str(count))
        self.val_fps.setText(f"{fps:.1f}")
        self.val_conf.setText(f"{conf:.2f}")
        self.val_iou.setText(f"{iou:.2f}")

    def log(self, msg):
        self.log_label.setText(msg)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN WINDOW
# ═══════════════════════════════════════════════════════════════════════════════
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DetectLens — Text Detection Suite")
        self.resize(1280, 800)
        self.setMinimumSize(960, 640)
        self.setStyleSheet(GLOBAL_QSS)

        self._thread    = None
        self.yolo_model = None
        self.letter_mod = None

        # ── central ──────────────────────────────────────────────────────────
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # navbar
        self.navbar = NavBar()
        root.addWidget(self.navbar)

        # body
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        # param panel
        self.params = ParamPanel()
        body.addWidget(self.params)

        # right side
        right = QVBoxLayout()
        right.setContentsMargins(14, 14, 14, 0)
        right.setSpacing(10)

        # toolbar
        toolbar = QHBoxLayout()
        toolbar.setSpacing(10)

        self.btn_load   = QPushButton("⬆  Load Models")
        self.btn_start  = accent_btn("▶  Start",  SUCCESS)
        self.btn_stop   = accent_btn("■  Stop",   DANGER)
        self.btn_snap   = accent_btn("📷 Snapshot", WARN)

        self.btn_stop.setEnabled(False)
        self.btn_snap.setEnabled(False)

        self.prog_bar = QProgressBar()
        self.prog_bar.setRange(0, 0)   # indeterminate
        self.prog_bar.setFixedHeight(6)
        self.prog_bar.setVisible(False)

        toolbar.addWidget(self.btn_load)
        toolbar.addWidget(self.btn_start)
        toolbar.addWidget(self.btn_stop)
        toolbar.addWidget(self.btn_snap)
        toolbar.addStretch()

        right.addLayout(toolbar)
        right.addWidget(self.prog_bar)

        # camera
        self.cam_view = CameraView()
        right.addWidget(self.cam_view, stretch=1)

        body.addLayout(right, stretch=1)
        root.addLayout(body, stretch=1)

        # results
        self.results = ResultsPanel()
        root.addWidget(self.results)

        # ── signals ──────────────────────────────────────────────────────────
        self.btn_load.clicked.connect(self._load_models)
        self.btn_start.clicked.connect(self._start)
        self.btn_stop.clicked.connect(self._stop)
        self.btn_snap.clicked.connect(self._snapshot)

        self.params.yolo_browse.clicked.connect(
            lambda: self._browse(self.params.yolo_path, "YOLO model (*.pt)"))
        self.params.letter_browse.clicked.connect(
            lambda: self._browse(self.params.letter_path, "Letter model (*.h5)"))
        self.params.src_browse.clicked.connect(self._browse_source)
        self.params.src_type.currentIndexChanged.connect(self._src_type_changed)

        self._src_type_changed(0)

    # ── helpers ───────────────────────────────────────────────────────────────
    def _browse(self, line_edit, filter_str):
        path, _ = QFileDialog.getOpenFileName(self, "Select File", "", filter_str)
        if path:
            line_edit.setText(path)

    def _browse_source(self):
        idx = self.params.src_type.currentIndex()
        if idx == 1:  # video
            path, _ = QFileDialog.getOpenFileName(self, "Select Video",
                "", "Video files (*.mp4 *.avi *.mkv *.mov *.wmv)")
        elif idx == 2:  # image
            path, _ = QFileDialog.getOpenFileName(self, "Select Image",
                "", "Images (*.jpg *.jpeg *.png *.bmp)")
        elif idx == 3:  # folder
            path = QFileDialog.getExistingDirectory(self, "Select Folder")
        else:
            return
        if path:
            self.params.src_input.setText(path)

    def _src_type_changed(self, idx):
        # USB cam → show numeric index hint
        if idx == 0:
            self.params.src_input.setPlaceholderText("Camera index (0, 1, …)")
            self.params.src_browse.setEnabled(False)
        elif idx == 4:
            self.params.src_input.setPlaceholderText("rtsp://… or http://…")
            self.params.src_browse.setEnabled(False)
        else:
            self.params.src_input.setPlaceholderText("File / folder path…")
            self.params.src_browse.setEnabled(True)

    def _load_models(self):
        if not MODELS_AVAILABLE:
            self.results.log("ERROR: ultralytics / tensorflow not installed.")
            self.navbar.set_status("ERROR")
            return

        yolo_p   = self.params.yolo_path.text().strip()
        letter_p = self.params.letter_path.text().strip()

        if not yolo_p or not os.path.exists(yolo_p):
            self.results.log("YOLO model path invalid or not found.")
            return
        if not letter_p or not os.path.exists(letter_p):
            self.results.log("Letter model path invalid or not found.")
            return

        self.prog_bar.setVisible(True)
        self.btn_load.setEnabled(False)
        self.navbar.set_status("LOADING")
        self.results.log("Loading models, please wait…")
        QApplication.processEvents()

        try:
            self.yolo_model = YOLO(yolo_p, task='detect')
            self.letter_mod = load_model(letter_p)
            self.results.log(f"Models loaded ✓  YOLO: {os.path.basename(yolo_p)}  |  Letter: {os.path.basename(letter_p)}")
            self.navbar.set_status("IDLE")
        except Exception as e:
            self.results.log(f"ERROR loading models: {e}")
            self.navbar.set_status("ERROR")
        finally:
            self.prog_bar.setVisible(False)
            self.btn_load.setEnabled(True)

    def _resolve_source(self):
        idx  = self.params.src_type.currentIndex()
        src  = self.params.src_input.text().strip()
        types = {0: 'usb', 1: 'video', 2: 'image', 3: 'folder', 4: 'ipcam'}
        stype = types[idx]
        if stype == 'usb':
            try:
                src = int(src)
            except ValueError:
                src = 0
        return src, stype

    def _start(self):
        if self.yolo_model is None or self.letter_mod is None:
            self.results.log("Please load models first.")
            return

        src, stype = self._resolve_source()

        resize = self.params.res_enable.isChecked()
        resW = int(self.params.res_w.text() or 640)
        resH = int(self.params.res_h.text() or 480)
        save_crops = self.params.save_crops.isChecked()
        try:
            max_crops = int(self.params.max_crops.text())
        except ValueError:
            max_crops = 100

        self._thread = InferenceThread(
            yolo_model   = self.yolo_model,
            letter_model = self.letter_mod,
            source       = src,
            source_type  = stype,
            conf_thresh  = self.params.conf_thresh,
            iou_thresh   = self.params.iou_thresh,
            resize       = resize,
            resW         = resW, resH = resH,
            save_crops   = save_crops,
            max_crops    = max_crops,
        )
        self._thread.frame_ready.connect(self._on_frame)
        self._thread.finished_sig.connect(self._on_finished)
        self._thread.start()

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_snap.setEnabled(True)
        self.navbar.set_status("RUNNING")
        self.results.log("Detection running…")

    def _stop(self):
        if self._thread:
            self._thread.stop()
            self._thread.wait(3000)
        self._on_finished()

    def _on_frame(self, frame, count, fps):
        self.cam_view.update_frame(frame)
        self.results.update_stats(count, fps,
                                   self.params.conf_thresh,
                                   self.params.iou_thresh)
        self.results.log(f"Frame processed — {count} detection(s)  |  {fps:.1f} FPS")
        self._last_frame = frame.copy()

    def _on_finished(self):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_snap.setEnabled(False)
        self.navbar.set_status("IDLE")
        self.results.log("Detection stopped.")
        self.cam_view.show_placeholder()

    def _snapshot(self):
        if hasattr(self, '_last_frame'):
            path, _ = QFileDialog.getSaveFileName(self, "Save Snapshot",
                "snapshot.jpg", "JPEG (*.jpg);;PNG (*.png)")
            if path:
                cv2.imwrite(path, self._last_frame)
                self.results.log(f"Snapshot saved → {path}")

    def closeEvent(self, event):
        self._stop()
        event.accept()


# ═══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())