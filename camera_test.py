# ================== IMPORT ==================
import sys
import time
from typing import Dict, List

sys.path.insert(0, "./detection_module")

import cv2
import torch
import numpy as np

from detection_module.models.common import DetectMultiBackend
from detection_module.utils.general import non_max_suppression, scale_coords, xyxy2xywh
from detection_module.utils.plots import Annotator, colors
from tracking_module.deep_sort import DeepSort


# ================== CONFIG ==================
MODEL_WEIGHTS = "yolov5n.pt"
DEEPSORT_CKPT = "ckpt.t7"

# Windows test:
# thu 0 truoc, neu khong dung webcam USB thi doi thanh 1
CAMERA_SOURCE = 1

FRAME_W = 640
FRAME_H = 480

# chi detect person trong COCO
PERSON_CLASS_ID = 0
DET_CONF_THRES = 0.50
DET_IOU_THRES = 0.50

# track phai ton tai lien tuc it nhat N frame moi tinh la phat hien on dinh
MIN_STABLE_FRAMES = 3
TRACK_TTL_SEC = 1.5

SHOW_FPS = True
WINDOW_NAME = "Person Detection Test"


# ================== PREPROCESS ==================
def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    shape = img.shape[:2]  # (h, w)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))

    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    img = cv2.copyMakeBorder(
        img,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=color
    )
    return img


# ================== UTILS ==================
def bbox_iou_xyxy(box1: np.ndarray, box2: np.ndarray) -> float:
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])

    inter_w = max(0.0, xB - xA)
    inter_h = max(0.0, yB - yA)
    inter_area = inter_w * inter_h

    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])

    denom = area1 + area2 - inter_area
    if denom <= 0:
        return 0.0
    return inter_area / denom


def match_track_conf(track_bbox: np.ndarray,
                     det_boxes_xyxy: List[np.ndarray],
                     det_confs: List[float]) -> float:
    best_iou = 0.0
    best_conf = 0.0
    for det_box, det_conf in zip(det_boxes_xyxy, det_confs):
        iou = bbox_iou_xyxy(track_bbox, det_box)
        if iou > best_iou:
            best_iou = iou
            best_conf = det_conf
    return best_conf


# ================== STATE ==================
track_state: Dict[int, Dict[str, float]] = {}


# ================== PREDICT ==================
def process_frame(model, deepsort, frame):
    global track_state

    t0 = time.time()
    img_org = frame.copy()

    # preprocess
    img = letterbox(frame, (640, 640))
    img = img[:, :, ::-1].transpose(2, 0, 1)   # BGR -> RGB, HWC -> CHW
    img = np.ascontiguousarray(img)

    img = torch.from_numpy(img).float() / 255.0
    img = img.unsqueeze(0)

    # inference: chi detect class person
    pred = model(img)
    pred = non_max_suppression(
        pred,
        DET_CONF_THRES,
        DET_IOU_THRES,
        classes=PERSON_CLASS_ID
    )

    annotator = Annotator(img_org, line_width=2)
    now = time.time()

    person_detected = False
    stable_ids = []

    for det in pred:
        if det is None or len(det) == 0:
            continue

        det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img_org.shape).round()

        xywhs = xyxy2xywh(det[:, 0:4])
        confs = det[:, 4]
        clss = det[:, 5]

        det_boxes_xyxy = [box.cpu().numpy() for box in det[:, 0:4]]
        det_confs = [float(c) for c in confs.cpu().numpy()]

        outputs = deepsort.update(xywhs.cpu(), confs.cpu(), clss.cpu(), img_org)

        if len(outputs) > 0:
            for output in outputs:
                x1, y1, x2, y2, track_id, cls = output[:6]
                track_id = int(track_id)

                bbox = np.array([x1, y1, x2, y2], dtype=float)
                matched_conf = match_track_conf(bbox, det_boxes_xyxy, det_confs)

                if track_id not in track_state:
                    track_state[track_id] = {
                        "frames": 1,
                        "last_seen": now,
                        "best_conf": matched_conf
                    }
                else:
                    track_state[track_id]["frames"] += 1
                    track_state[track_id]["last_seen"] = now
                    track_state[track_id]["best_conf"] = max(
                        track_state[track_id]["best_conf"],
                        matched_conf
                    )

                is_stable = track_state[track_id]["frames"] >= MIN_STABLE_FRAMES

                label = f"ID {track_id} person {matched_conf:.2f}"
                if is_stable:
                    label += " STABLE"
                    person_detected = True
                    stable_ids.append(track_id)

                annotator.box_label(
                    [int(x1), int(y1), int(x2), int(y2)],
                    label,
                    color=colors(0, True)
                )

    # xoa track cu
    remove_ids = []
    for tid, st in track_state.items():
        if (now - st["last_seen"]) > TRACK_TTL_SEC:
            remove_ids.append(tid)
    for tid in remove_ids:
        del track_state[tid]

    result = annotator.result()

    # overlay status
    status_text = "PERSON DETECTED" if person_detected else "NO PERSON"
    status_color = (0, 255, 0) if person_detected else (0, 0, 255)
    cv2.putText(
        result,
        status_text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        status_color,
        2
    )

    if stable_ids:
        cv2.putText(
            result,
            f"Stable IDs: {stable_ids}",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

    if SHOW_FPS:
        fps = 1.0 / max(time.time() - t0, 1e-6)
        cv2.putText(
            result,
            f"FPS: {fps:.1f}",
            (10, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    return result


# ================== MAIN ==================
if __name__ == "__main__":
    print("[INFO] Loading DeepSort...")
    deepsort = DeepSort(model_path=DEEPSORT_CKPT, use_cuda=False)

    print("[INFO] Loading YOLO model...")
    model = DetectMultiBackend(weights=MODEL_WEIGHTS, device="cpu")

    print("[INFO] Opening webcam...")
    cap = cv2.VideoCapture(CAMERA_SOURCE, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    if not cap.isOpened():
        print("[ERROR] Khong mo duoc webcam")
        sys.exit(1)

    print("[INFO] Running. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Khong doc duoc frame")
            break

        result = process_frame(model, deepsort, frame)
        cv2.imshow(WINDOW_NAME, result)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Closed.")