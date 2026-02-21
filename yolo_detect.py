import os
import sys
import argparse
import glob
import time

import cv2
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model


# ---------------- CONFIG ----------------
CROP_DIR = "crops"
os.makedirs(CROP_DIR, exist_ok=True)

crop_index = 0
MAX_CROPS = 100
SAVE_CROPS = False   # 🔴 Set True ONLY when collecting dataset

IMG_SIZE = 64
LETTER_MODEL_PATH = "letter_model.h5"


# ---------------- LOAD LETTER MODEL ----------------
if not os.path.exists(LETTER_MODEL_PATH):
    print("ERROR: letter_model.h5 not found. Train the letter classifier first.")
    sys.exit(0)

letter_model = load_model(LETTER_MODEL_PATH)

def predict_letter(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    norm = resized.astype(np.float32) / 255.0
    norm = np.expand_dims(norm, axis=(0, -1))  # (1, 64, 64, 1)

    pred = letter_model.predict(norm, verbose=0)[0]
    cls = int(np.argmax(pred))

    return "C" if cls == 0 else "T"


# ---------------- ARGUMENT PARSING ----------------
parser = argparse.ArgumentParser()
parser.add_argument('--model', required=True)
parser.add_argument('--source', required=True)
parser.add_argument('--thresh', default=0.5)
parser.add_argument('--resolution', default=None)
parser.add_argument('--record', action='store_true')
args = parser.parse_args()

model_path = args.model
img_source = args.source
min_thresh = float(args.thresh)
user_res = args.resolution
record = args.record


# ---------------- LOAD YOLO ----------------
if not os.path.exists(model_path):
    print('ERROR: YOLO model not found.')
    sys.exit(0)

model = YOLO(model_path, task='detect')
labels = model.names


# ---------------- SOURCE PARSING ----------------
img_ext_list = ['.jpg','.jpeg','.png','.bmp']
vid_ext_list = ['.avi','.mov','.mp4','.mkv','.wmv']

if os.path.isdir(img_source):
    source_type = 'folder'
elif os.path.isfile(img_source):
    _, ext = os.path.splitext(img_source)
    if ext.lower() in img_ext_list:
        source_type = 'image'
    elif ext.lower() in vid_ext_list:
        source_type = 'video'
    else:
        print('Unsupported file type.')
        sys.exit(0)
elif img_source.startswith('http'):
    source_type = 'ipcam'
elif img_source.startswith('rtsp://'):
    source_type = 'rtsp'
elif 'usb' in img_source:
    source_type = 'usb'
    usb_idx = int(img_source[3:])
else:
    print('Invalid source.')
    sys.exit(0)


# ---------------- RESOLUTION ----------------
resize = False
if user_res:
    resize = True
    resW, resH = map(int, user_res.split('x'))


# ---------------- VIDEO INIT ----------------
if source_type == 'image':
    imgs_list = [img_source]
elif source_type == 'folder':
    imgs_list = [f for f in glob.glob(img_source + '/*') if os.path.splitext(f)[1].lower() in img_ext_list]
else:
    if source_type == 'video':
        cap = cv2.VideoCapture(img_source)
    elif source_type == 'usb':
        cap = cv2.VideoCapture(usb_idx)
    else:
        cap = cv2.VideoCapture(img_source)


# ---------------- MAIN LOOP ----------------
avg_frame_rate = 0
frame_rate_buffer = []

while True:
    t_start = time.perf_counter()

    if source_type in ['image','folder']:
        if not imgs_list:
            break
        frame = cv2.imread(imgs_list.pop(0))
        if frame is None:
            continue
    else:
        ret, frame = cap.read()
        if not ret:
            break

    if resize:
        frame = cv2.resize(frame, (resW, resH))

    results = model(frame, conf=0.65, iou=0.5, verbose=False)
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

        letter = predict_letter(crop)

        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0,255,255), 2)
        cv2.putText(frame, f"{letter} ({int(conf*100)}%)",
                    (xmin, max(ymin-10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

        object_count += 1

        # 🔒 Cropping disabled by default
        if SAVE_CROPS and crop_index < MAX_CROPS:
            cv2.imwrite(os.path.join(CROP_DIR, f"crop_{crop_index:05d}.jpg"), crop)
            crop_index += 1

    cv2.putText(frame, f'Objects: {object_count}', (10,40),
                cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,255), 2)

    cv2.imshow("YOLO + Letter Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    t_stop = time.perf_counter()
    frame_rate_buffer.append(1/(t_stop - t_start))
    if len(frame_rate_buffer) > 50:
        frame_rate_buffer.pop(0)
    avg_frame_rate = np.mean(frame_rate_buffer)


# ---------------- CLEANUP ----------------
print(f"Average FPS: {avg_frame_rate:.2f}")
if source_type not in ['image','folder']:
    cap.release()
cv2.destroyAllWindows()