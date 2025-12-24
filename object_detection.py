import cv2
import numpy as np
import imutils
from imutils.video import FPS
import time
import os
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# ---------------------------
# 1. Model Paths
# ---------------------------
prototxt = "models/deploy.prototxt"
model = "models/mobilenet_iter_73000.caffemodel"

if not os.path.exists(prototxt) or not os.path.exists(model):
    print("[ERROR] Model files not found! Check 'models' folder.")
    exit()

print("[INFO] Loading Caffe model...")
net = cv2.dnn.readNetFromCaffe(prototxt, model)

# ---------------------------
# 2. Class Labels
# ---------------------------
CLASSES = [
    "background",
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]

COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))
confidence_threshold = 0.2


# ---------------------------
# Detection Function
# ---------------------------
def detect_objects(frame):
    frame = imutils.resize(frame, width=600)
    (h, w) = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5
    )

    net.setInput(blob)
    detections = net.forward()

    for i in np.arange(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > confidence_threshold:
            idx = int(detections[0, 0, i, 1])
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            label = f"{CLASSES[idx]}: {confidence*100:.2f}%"
            cv2.rectangle(frame, (startX, startY), (endX, endY), COLORS[idx], 2)
            y = startY - 15 if startY - 15 > 15 else startY + 15
            cv2.putText(
                frame, label, (startX, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[idx], 2
            )

    return frame


# ---------------------------
# Menu
# ---------------------------
time.sleep(0.3)
print("\n===============================")
print("   REAL-TIME OBJECT DETECTION")
print("===============================\n")
print("Choose input mode:")
print("1. Webcam")
print("2. Image (Choose from File Explorer)")
print("3. Video (Choose from File Explorer)")
print("===============================\n")

choice = input("Enter choice (1/2/3): ").strip()

# ---------------------------
# Option 1: Webcam
# ---------------------------
if choice == "1":
    print("[INFO] Starting webcam...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Webcam not found.")
        exit()

    fps = FPS().start()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        output = detect_objects(frame)
        cv2.imshow("Webcam Detection", output)
        fps.update()

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    fps.stop()
    print(f"[INFO] FPS: {fps.fps():.2f}")
    cap.release()
    cv2.destroyAllWindows()


# ---------------------------
# Option 2: Image using File Picker
# ---------------------------
elif choice == "2":
    Tk().withdraw()  # Hide tkinter root window
    file_path = askopenfilename(
        title="Select Image", filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")]
    )

    if not file_path:
        print("[ERROR] No file selected.")
        exit()

    frame = cv2.imread(file_path)
    output = detect_objects(frame)

    cv2.imshow("Image Detection", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ---------------------------
# Option 3: Video using File Picker
# ---------------------------
elif choice == "3":
    Tk().withdraw()
    file_path = askopenfilename(
        title="Select Video", filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv")]
    )

    if not file_path:
        print("[ERROR] No file selected.")
        exit()

    cap = cv2.VideoCapture(file_path)
    fps = FPS().start()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        output = detect_objects(frame)
        cv2.imshow("Video Detection", output)
        fps.update()

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    fps.stop()
    print(f"[INFO] FPS: {fps.fps():.2f}")
    cap.release()
    cv2.destroyAllWindows()

else:
    print("[ERROR] Invalid choice.")
