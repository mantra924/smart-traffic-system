import cv2
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── DEBUG: will print every time you run main.py ──
print("------- DEBUG -------")
print("Folder      :", BASE_DIR)
print("weights     :", os.path.exists(os.path.join(BASE_DIR, "yolov3.weights")))
print("cfg         :", os.path.exists(os.path.join(BASE_DIR, "yolov3.cfg")))
print("coco.names  :", os.path.exists(os.path.join(BASE_DIR, "coco.names")))
print("traffic.mp4 :", os.path.exists(os.path.join(BASE_DIR, "traffic.mp4")))
print("---------------------")

net = cv2.dnn.readNet(
    os.path.join(BASE_DIR, "yolov3.weights"),
    os.path.join(BASE_DIR, "yolov3.cfg")
)

with open(os.path.join(BASE_DIR, "coco.names"), "r") as f:
    classes = f.read().strip().split("\n")

layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

VEHICLE_CLASSES = ["car", "bus", "truck", "motorbike"]


def detect_vehicles(frame):
    height, width, _ = frame.shape

    blob = cv2.dnn.blobFromImage(frame, 1 / 255, (416, 416), swapRB=True)
    net.setInput(blob)
    outputs = net.forward(output_layers)

    boxes, confidences, class_ids = [], [], []

    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]

            # Lowered threshold from 0.5 to 0.3 to catch more vehicles
            if confidence > 0.3 and classes[class_id] in VEHICLE_CLASSES:
                cx = int(detection[0] * width)
                cy = int(detection[1] * height)
                w  = int(detection[2] * width)
                h  = int(detection[3] * height)
                x  = int(cx - w / 2)
                y  = int(cy - h / 2)

                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.3, 0.4)
    count = 0

    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = boxes[i]
            label = classes[class_ids[i]]
            conf  = confidences[i]
            count += 1

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # DEBUG: print count per frame
    print(f"  detect_vehicles() -> count = {count}")

    return frame, count


def capture_lane_counts(sources: dict) -> dict:
    counts = {}
    for lane, source in sources.items():
        cap = cv2.VideoCapture(source)
        ret, frame = cap.read()
        cap.release()

        if ret:
            _, count = detect_vehicles(frame)
            counts[lane] = count
        else:
            counts[lane] = 0
            print(f"WARNING: Could not read from source for {lane}: {source}")

    return counts