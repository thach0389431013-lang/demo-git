# ================== IMPORT ==================
import sys
sys.path.insert(0, './detection_module')

import cv2
import torch
import numpy as np

from detection_module.models.common import DetectMultiBackend
from detection_module.utils.general import non_max_suppression, scale_coords, xyxy2xywh
from detection_module.utils.plots import Annotator, colors
from tracking_module.deep_sort import DeepSort

# ================== LABEL ==================
class_label = ['person', 'head']

# ================== PREPROCESS ==================
def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    shape = img.shape[:2]

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))

    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    img = cv2.copyMakeBorder(img, int(dh), int(dh), int(dw), int(dw),
                             cv2.BORDER_CONSTANT, value=color)

    return img

# ================== PREDICT ==================
def predict(model, deepsort, img):

    img_org = img.copy()

    # preprocess
    img = letterbox(img, (640, 640))
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img)

    img = torch.from_numpy(img).float() / 255.0
    img = img.unsqueeze(0)

    # inference
    pred = model(img)
    pred = non_max_suppression(pred, 0.5, 0.5, classes=0)

    for det in pred:
        annotator = Annotator(img_org, line_width=2)

        if det is not None and len(det):
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img_org.shape).round()

            xywhs = xyxy2xywh(det[:, 0:4])
            confs = det[:, 4]
            clss = det[:, 5]

            outputs = deepsort.update(xywhs.cpu(), confs.cpu(), clss.cpu(), img_org)

            if len(outputs) > 0:
                for j, (output, conf) in enumerate(zip(outputs, confs)):
                    bboxes = output[0:4]
                    track_id = int(output[4])
                    cls = int(output[5])

                    label = f"{track_id} {class_label[cls]} {conf:.2f}"
                    annotator.box_label(bboxes, label, color=colors(cls, True))

        img_org = annotator.result()

    return img_org


# ================== MAIN ==================
if __name__ == "__main__":

    print("🚀 Loading model...")

    # Load DeepSort
    deepsort = DeepSort(model_path='ckpt.t7', use_cuda=False)

    # Load YOLO
    model = DetectMultiBackend(weights='yolov5n.pt', device='cpu')

    print("✅ Model loaded. Opening webcam...")

    # Webcam (USB)
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("❌ Không mở được webcam")
        exit()

    while True:
        ret, frame = cap.read()

        if not ret:
            print("❌ Không đọc được frame")
            break

        frame = predict(model, deepsort, frame)

        cv2.imshow("YOLO + DeepSort Tracking", frame)

        # nhấn q để thoát
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()